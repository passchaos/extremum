//! Paired v0.1.6 measurements for checked exact-rational 0–1 knapsack cover cuts +
//! sequential lifting (`exact_cover`), exact-rational 0–1 binary probing (`exact_probe`),
//! and updated pre-observation `.reliability` branching across:
//! - Multi-dimensional 0–1 Knapsack (`Knap18`, `Knap24`)
//! - Generalized Assignment (`GAP3x10`)
//! - Binary Set Packing + Conflict Implications (`ConflictPack16`)
//! - `K8` cyclic DAG extraction (neutral/overhead check on non-knapsack rows)
//! - `DagSched12` and `DagSched16` binary DAG scheduling (testing `exact_probe`, `reliability=1`, and `exact_cover`)
//! Honest reporting: includes both speedups/node-cuts AND neutral/slower cases! CPU-only.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;

const BenchInstance = struct {
    model: ex.Model,
    oracle_obj: f64,
};

fn buildMultiKnapsack(g: A, comptime n: usize) !BenchInstance {
    comptime std.debug.assert(n <= 26);
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var profits: [n]i32 = undefined;
    var w1: [n]i32 = undefined;
    var w2: [n]i32 = undefined;
    var w3: [n]i32 = undefined;
    var sum1: i32 = 0;
    var sum2: i32 = 0;
    var sum3: i32 = 0;
    for (0..n) |i| {
        // Structured heavy + medium weights where LP relaxation takes fractional covers
        // and sequential cover lifting derives strong alpha >= 2 coefficients!
        w1[i] = if (i % 5 == 0) @intCast(22 + (i % 4) * 3) else @intCast(9 + (i * 3) % 7);
        w2[i] = if (i % 4 == 1) @intCast(24 + (i % 3) * 2) else @intCast(8 + (i * 5) % 8);
        w3[i] = if (i % 6 == 2) @intCast(25 + (i % 3) * 3) else @intCast(10 + (i * 7) % 6);
        profits[i] = @intCast(@divTrunc(w1[i] + w2[i] + w3[i], 2) + @as(i32, @intCast((i * 3) % 5)) + 3);
        _ = try m.addBinary(@floatFromInt(-profits[i]));
        sum1 += w1[i];
        sum2 += w2[i];
        sum3 += w3[i];
    }
    const cap1 = @divTrunc(sum1 * 38, 100);
    const cap2 = @divTrunc(sum2 * 38, 100);
    const cap3 = @divTrunc(sum3 * 38, 100);

    var t1: [n]ex.model.Term = undefined;
    var t2: [n]ex.model.Term = undefined;
    var t3: [n]ex.model.Term = undefined;
    for (0..n) |i| {
        t1[i] = .{ .variable = i, .coefficient = @floatFromInt(w1[i]) };
        t2[i] = .{ .variable = i, .coefficient = @floatFromInt(w2[i]) };
        t3[i] = .{ .variable = i, .coefficient = @floatFromInt(w3[i]) };
    }
    _ = try m.addConstraint(&t1, -ex.model.inf, @floatFromInt(cap1));
    _ = try m.addConstraint(&t2, -ex.model.inf, @floatFromInt(cap2));
    _ = try m.addConstraint(&t3, -ex.model.inf, @floatFromInt(cap3));

    // Exact recursive branch-and-bound oracle over 0-1 assignments (pure integer arithmetic).
    const Oracle = struct {
        p: []const i32,
        a1: []const i32,
        a2: []const i32,
        a3: []const i32,
        sfx: [n + 1]i32,
        best: i32 = 0,
        fn dfs(self: *@This(), idx: usize, r1: i32, r2: i32, r3: i32, cur: i32) void {
            if (cur + self.sfx[idx] <= self.best) return;
            if (idx == self.p.len) {
                if (cur > self.best) self.best = cur;
                return;
            }
            if (self.a1[idx] <= r1 and self.a2[idx] <= r2 and self.a3[idx] <= r3) {
                self.dfs(idx + 1, r1 - self.a1[idx], r2 - self.a2[idx], r3 - self.a3[idx], cur + self.p[idx]);
            }
            self.dfs(idx + 1, r1, r2, r3, cur);
        }
    };
    var sfx: [n + 1]i32 = @splat(0);
    var k = n;
    while (k > 0) {
        k -= 1;
        sfx[k] = sfx[k + 1] + profits[k];
    }
    var oracle = Oracle{ .p = &profits, .a1 = &w1, .a2 = &w2, .a3 = &w3, .sfx = sfx };
    oracle.dfs(0, cap1, cap2, cap3, 0);
    return .{ .model = m, .oracle_obj = @floatFromInt(-oracle.best) };
}

fn buildGap3x10(g: A) !BenchInstance {
    // 3 machines, 10 jobs (30 binary assignment variables x_{m,j} in {0, 1}):
    // Tight capacity + negatively correlated cost-vs-weight so LP relaxation is heavily fractional!
    const M = 3;
    const J = 10;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var cost: [M][J]i32 = undefined;
    var req: [M][J]i32 = undefined;
    const caps = [M]i32{ 33, 34, 32 };
    for (0..M) |mi| for (0..J) |ji| {
        req[mi][ji] = @intCast(7 + ((mi * 5 + ji * 4) % 9));
        // Heavy jobs have cheaper cost on their congested machine -> strong fractional cover!
        cost[mi][ji] = @intCast(28 - req[mi][ji] + @as(i32, @intCast((mi * 3 + ji * 7) % 6)));
        _ = try m.addBinary(@floatFromInt(cost[mi][ji]));
    };
    for (0..J) |ji| {
        var terms: [M]ex.model.Term = undefined;
        for (0..M) |mi| terms[mi] = .{ .variable = mi * J + ji, .coefficient = 1 };
        _ = try m.addConstraint(&terms, 1, 1);
    }
    for (0..M) |mi| {
        var terms: [J]ex.model.Term = undefined;
        for (0..J) |ji| terms[ji] = .{ .variable = mi * J + ji, .coefficient = @floatFromInt(req[mi][ji]) };
        _ = try m.addConstraint(&terms, -ex.model.inf, @floatFromInt(caps[mi]));
    }

    // Exact brute-force over 3^10 = 59049 job-to-machine assignments!
    var best: i32 = std.math.maxInt(i32);
    var total_choices: usize = 1;
    for (0..J) |_| total_choices *= M;
    for (0..total_choices) |code_raw| {
        var code = code_raw;
        var load = [M]i32{ 0, 0, 0 };
        var csum: i32 = 0;
        for (0..J) |ji| {
            const mi = code % M;
            code /= M;
            load[mi] += req[mi][ji];
            csum += cost[mi][ji];
        }
        if (load[0] <= caps[0] and load[1] <= caps[1] and load[2] <= caps[2]) {
            best = @min(best, csum);
        }
    }
    return .{ .model = m, .oracle_obj = @floatFromInt(best) };
}

fn buildConflictPack16(g: A) !BenchInstance {
    // 16 binary items + 4 auxiliary integer parity/capacity variables where:
    // - Several binary variables trigger two-row parity/capacity conflicts under x_i = 1
    //   that plain FBBT misses (`exact_probe` fixes them at root!), AND
    // - Remaining active binaries participate in 2 tight knapsack packing constraints (`exact_cover`).
    const N = 16;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var profits: [N]i32 = undefined;
    var w1: [N]i32 = undefined;
    var w2: [N]i32 = undefined;
    for (0..N) |i| {
        profits[i] = @intCast(12 + ((i * 7) % 11));
        w1[i] = @intCast(7 + ((i * 5) % 9));
        w2[i] = @intCast(8 + ((i * 3) % 8));
        _ = try m.addBinary(@floatFromInt(-profits[i]));
    }
    // 4 integer auxiliaries y_0..y_3 in [0, 4] with 0 cost:
    // For k = 0..3, item `b = 4*k` has `2*y_k - 6*x_b >= -5` and `2*y_k + 8*x_b <= 9`:
    // - Plain FBBT keeps x_b in [0, 1] and y_k in [0, 4];
    // - Probing x_b = 1 gives 2*y_k >= 1 => y_k >= 1 AND 2*y_k <= 1 => y_k <= 0 -> contradiction!
    //   So `exact_probe` fixes x_0 = x_4 = x_8 = x_12 = 0 at root!
    for (0..4) |k| {
        const y = try m.addInteger(0, 4, 0);
        const b = 4 * k;
        _ = try m.addConstraint(&.{ .{ .variable = b, .coefficient = -6 }, .{ .variable = y, .coefficient = 2 } }, -5, ex.model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = b, .coefficient = 8 }, .{ .variable = y, .coefficient = 2 } }, -ex.model.inf, 9);
    }
    var t1: [N]ex.model.Term = undefined;
    var t2: [N]ex.model.Term = undefined;
    for (0..N) |i| {
        t1[i] = .{ .variable = i, .coefficient = @floatFromInt(w1[i]) };
        t2[i] = .{ .variable = i, .coefficient = @floatFromInt(w2[i]) };
    }
    const cap1: i32 = 46;
    const cap2: i32 = 48;
    _ = try m.addConstraint(&t1, -ex.model.inf, @floatFromInt(cap1));
    _ = try m.addConstraint(&t2, -ex.model.inf, @floatFromInt(cap2));

    var best: i32 = 0;
    for (0..(@as(usize, 1) << N)) |mask| {
        // Check parity/conflict auxiliaries on k = 0..3 (x_{4k} must be 0 for integer y_k in [0, 4] to exist):
        if ((mask & ((1 << 0) | (1 << 4) | (1 << 8) | (1 << 12))) != 0) continue;
        var s1: i32 = 0;
        var s2: i32 = 0;
        var p: i32 = 0;
        for (0..N) |i| if (((mask >> @as(u5, @intCast(i))) & 1) != 0) {
            s1 += w1[i];
            s2 += w2[i];
            p += profits[i];
        };
        if (s1 <= cap1 and s2 <= cap2 and p > best) best = p;
    }
    return .{ .model = m, .oracle_obj = @floatFromInt(-best) };
}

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

fn buildBinaryDagScheduling(g: A, comptime ntasks: usize) !BenchInstance {
    comptime std.debug.assert(ntasks >= 4 and ntasks <= 16 and ntasks % 2 == 0);
    var durations: [ntasks]i32 = undefined;
    var horizon: i32 = 0;
    for (0..ntasks) |i| {
        durations[i] = @intCast(((i * 5 + 3) % 7) + 2);
        horizon += durations[i];
    }
    const big_m: f64 = @floatFromInt(horizon + 10);
    const box_hi: f64 = @floatFromInt(horizon * 2);

    var edges: [ntasks][ntasks]bool = @splat(@splat(false));
    for (0..ntasks) |i| {
        if (i + 2 < ntasks) edges[i][i + 2] = true;
        if (i + 3 < ntasks) edges[i][i + 3] = true;
    }
    edges[0][1] = true;
    edges[0][2] = true;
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
    for (0..ntasks) |_| _ = try m.addInteger(0, box_hi, 0);
    const makespan = try m.addInteger(0, box_hi, 1);
    var order_vars: [num_pairs]usize = undefined;
    for (&order_vars) |*ov| ov.* = try m.addBinary(0);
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
    // y_p = 1 => s_b >= s_a + dur[a]; y_p = 0 => s_a >= s_b + dur[b].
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
    _ = try m.addConstraint(&.{.{ .variable = makespan, .coefficient = 1 }}, -ex.model.inf, @floatFromInt(horizon));

    var best_ms: i32 = std.math.maxInt(i32);
    for (0..(@as(usize, 1) << num_pairs)) |mask| {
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
    return .{ .model = m, .oracle_obj = @floatFromInt(best_ms) };
}

const RunStats = struct {
    p50_ms: f64,
    min_ms: f64,
    max_ms: f64,
    nodes: usize,
    cuts: usize,
    cov_adm: usize,
    cov_lift: usize,
    pre_tight: usize,
    probe_fix: usize,
    probe_bnd: usize,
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
        .cov_adm = 0,
        .cov_lift = 0,
        .pre_tight = 0,
        .probe_fix = 0,
        .probe_bnd = 0,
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
        last.cov_adm = s.exact_cover_stats.admitted;
        last.cov_lift = s.exact_cover_stats.lifted_variables;
        last.pre_tight = s.exact_presolve_stats.tightened_bounds;
        last.probe_fix = s.exact_presolve_stats.probe_fixings;
        last.probe_bnd = s.exact_presolve_stats.probe_bound_tightenings;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    last.p50_ms = samples[n / 2];
    last.min_ms = samples[0];
    last.max_ms = samples[n - 1];
    return last;
}

fn printRow(out: *std.Io.Writer, name: []const u8, r: RunStats) !void {
    try out.print(
        "{s:<32} p50={d:.3}ms ({d:.3}..{d:.3}) nodes={d} cuts={d} cov={d}(lift={d}) pre_b={d} prb_fix={d}/bnd={d}\n",
        .{ name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.cov_adm, r.cov_lift, r.pre_tight, r.probe_fix, r.probe_bnd },
    );
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.6 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});
    try out.flush();

    // 1. Multi-dimensional 0-1 Knapsack (Knap18, Knap24)
    inline for (.{ 18, 24 }) |nitems| {
        var inst = try buildMultiKnapsack(g, nitems);
        defer inst.model.deinit();
        var lbuf: [6][32]u8 = undefined;
        const p0 = try std.fmt.bufPrint(&lbuf[0], "Knap{d} default (v0.1.5)", .{nitems});
        const p1 = try std.fmt.bufPrint(&lbuf[1], "Knap{d} no-cuts baseline", .{nitems});
        const p2 = try std.fmt.bufPrint(&lbuf[2], "Knap{d} exact_cover (no lift)", .{nitems});
        const p3 = try std.fmt.bufPrint(&lbuf[3], "Knap{d} exact_cover (lifted)", .{nitems});
        const p4 = try std.fmt.bufPrint(&lbuf[4], "Knap{d} default + exact_cover", .{nitems});
        const p5 = try std.fmt.bufPrint(&lbuf[5], "Knap{d} cov+probe+rel(1)", .{nitems});
        try printRow(out, p0, try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, p1, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false }, inst.oracle_obj, 5));
        try printRow(out, p2, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false, .exact_cover = true, .exact_cover_options = .{ .lift = false } }, inst.oracle_obj, 5));
        try printRow(out, p3, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false, .exact_cover = true, .exact_cover_options = .{ .lift = true } }, inst.oracle_obj, 5));
        try printRow(out, p4, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_cover = true }, inst.oracle_obj, 5));
        try printRow(out, p5, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_cover = true, .exact_probe = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 2. Generalized Assignment (GAP3x10)
    {
        var inst = try buildGap3x10(g);
        defer inst.model.deinit();
        try printRow(out, "GAP3x10 default (v0.1.5)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 no-cuts baseline", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 exact_cover (lifted)", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false, .exact_cover = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 default + exact_cover", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_cover = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 cov+probe+rel(1)", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_cover = true, .exact_probe = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 3. ConflictPack16 (0-1 binary probing + knapsack cover cuts)
    {
        var inst = try buildConflictPack16(g);
        defer inst.model.deinit();
        try printRow(out, "ConfPack16 default (v0.1.5)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "ConfPack16 exact_presolve", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_presolve = true }, inst.oracle_obj, 5));
        try printRow(out, "ConfPack16 exact_probe", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_probe = true }, inst.oracle_obj, 5));
        try printRow(out, "ConfPack16 probe + exact_cover", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_probe = true, .exact_cover = true }, inst.oracle_obj, 5));
    }

    // 4. K8 cyclic DAG extraction (honest check on non-knapsack structure)
    {
        var m = try k8(g);
        defer m.deinit();
        try printRow(out, "K8 default (v0.1.5)", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000 }, 7.5, 5));
        try printRow(out, "K8 reliability(1)", try medianMs(io, &m, .{ .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 20000 }, 7.5, 5));
        try printRow(out, "K8 reliability(2)", try medianMs(io, &m, .{ .branching = .reliability, .reliability = 2, .strong_candidates = 2, .max_nodes = 20000 }, 7.5, 5));
        try printRow(out, "K8 exact_cover", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_cover = true }, 7.5, 5));
        try printRow(out, "K8 exact_probe", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_probe = true }, 7.5, 5));
    }

    // 5. Binary DAG-scheduling (12 and 16 tasks)
    inline for (.{ 12, 16 }) |ntasks| {
        var inst = try buildBinaryDagScheduling(g, ntasks);
        defer inst.model.deinit();
        var lbuf: [5][32]u8 = undefined;
        const p0 = try std.fmt.bufPrint(&lbuf[0], "DagSched{d} default (v0.1.5)", .{ntasks});
        const p1 = try std.fmt.bufPrint(&lbuf[1], "DagSched{d} exact_presolve", .{ntasks});
        const p2 = try std.fmt.bufPrint(&lbuf[2], "DagSched{d} exact_probe", .{ntasks});
        const p3 = try std.fmt.bufPrint(&lbuf[3], "DagSched{d} reliability(1)", .{ntasks});
        const p4 = try std.fmt.bufPrint(&lbuf[4], "DagSched{d} probe+cov+rel(1)", .{ntasks});
        try printRow(out, p0, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .strong_candidates = 2 }, inst.oracle_obj, 5));
        try printRow(out, p1, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .strong_candidates = 2, .exact_presolve = true }, inst.oracle_obj, 5));
        try printRow(out, p2, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .strong_candidates = 2, .exact_probe = true }, inst.oracle_obj, 5));
        try printRow(out, p3, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
        try printRow(out, p4, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_probe = true, .exact_cover = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }
}
