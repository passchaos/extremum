//! Paired v0.1.9 measurements for checked exact-rational 0-1 conflict graph, clique cuts &
//! implication propagation (`exact_conflict_clique`) and exact implied/variable bounds
//! (`exact_implied_bounds`) across:
//! - Maximum Weight Independent Set (`MaxIndSet24`): pairwise conflict cliques + node propagation
//! - Conflict Set-Packing (`ConfPack20`): pairwise conflicts + side knapsack
//! - Multi-Commodity Capacitated Network Design (`NetDes24`): aggregate big-M arc capacities
//!   disaggregated into exact VUB cuts (`q_{i,c} <= u_{i,c} * y_i`) beyond 1-row coeff tightening!
//! - Standard v0.1.8 `BigMFac14`, `LotSize16`, `GAP3x10`, and `K8` (wins + honest neutral/slower cases)
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;

const BenchRow = struct {
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    nodes: usize,
    cuts: usize,
    cg_edges: usize,
    cg_cuts: usize,
    cg_prop: usize,
    ib_rels: usize,
    ib_cuts: usize,
    ib_prop: usize,
    obj: f64,
};

fn medianMs(io: std.Io, m: *const ex.Model, opts: ex.milp.Options, expected_obj: ?f64, repeats: usize) !BenchRow {
    var times: [9]f64 = undefined;
    const n = @min(repeats, times.len);
    var out = BenchRow{
        .median_ms = 0,
        .min_ms = std.math.inf(f64),
        .max_ms = 0,
        .nodes = 0,
        .cuts = 0,
        .cg_edges = 0,
        .cg_cuts = 0,
        .cg_prop = 0,
        .ib_rels = 0,
        .ib_cuts = 0,
        .ib_prop = 0,
        .obj = 0,
    };
    for (0..n) |r| {
        const t0 = std.Io.Clock.awake.now(io);
        var sol = try m.solveMilp(opts);
        const t1 = std.Io.Clock.awake.now(io);
        defer sol.deinit();
        if (sol.status != .optimal) return error.UnexpectedStatus;
        if (!ex.milp.feasible(m, sol.x, 0, true)) return error.InfeasibleSolution;
        if (expected_obj) |eo| {
            if (@abs(sol.objective - eo) > 1e-6) return error.OracleMismatch;
        }
        const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        times[r] = ms;
        out.min_ms = @min(out.min_ms, ms);
        out.max_ms = @max(out.max_ms, ms);
        out.nodes = sol.nodes;
        out.cuts = sol.cuts;
        out.cg_edges = sol.exact_conflict_stats.row_edges + sol.exact_conflict_stats.probe_edges;
        out.cg_cuts = sol.exact_conflict_stats.admitted;
        out.cg_prop = sol.exact_conflict_stats.propagated_fixings + sol.exact_conflict_stats.propagated_cutoffs;
        out.ib_rels = sol.exact_implied_bounds_stats.relations_derived;
        out.ib_cuts = sol.exact_implied_bounds_stats.admitted;
        out.ib_prop = sol.exact_implied_bounds_stats.propagated_bounds + sol.exact_implied_bounds_stats.propagated_cutoffs;
        out.obj = sol.objective;
    }
    std.sort.pdq(f64, times[0..n], {}, std.sort.asc(f64));
    out.median_ms = times[n / 2];
    return out;
}

fn printRow(out: *std.Io.Writer, label: []const u8, r: BenchRow) !void {
    try out.print(
        "{s:<38} p50={d:.3}ms ({d:.3}..{d:.3}) nodes={d} cg={d}/{d}/{d} ib={d}/{d}/{d}\n",
        .{ label, r.median_ms, r.min_ms, r.max_ms, r.nodes, r.cg_edges, r.cg_cuts, r.cg_prop, r.ib_rels, r.ib_cuts, r.ib_prop },
    );
    try out.flush();
}

/// 1. MaxIndSet24: Maximum Weight Independent Set over overlapping 4-cliques & 3-cliques.
fn buildMaxIndSet24(g: A) !ex.Model {
    var m = ex.Model.init(g);
    errdefer m.deinit();
    const weights = [_]f64{
        11, 13, 12, 14, 10, 15, 11, 13,
        14, 12, 15, 11, 13, 10, 14, 12,
        15, 13, 11, 14, 12, 15, 13, 11,
    };
    for (weights) |w| _ = try m.addBinary(-w);

    var adj = [_][24]bool{[_]bool{false} ** 24} ** 24;
    for (0..6) |c| {
        const base = c * 4;
        for (0..4) |i| for (i + 1..4) |j| {
            adj[base + i][base + j] = true;
        };
    }
    const cross_cliques = [_][3]usize{
        .{ 2, 4, 8 },    .{ 3, 5, 9 },    .{ 6, 8, 12 },   .{ 7, 9, 13 },
        .{ 10, 12, 16 }, .{ 11, 13, 17 }, .{ 14, 16, 20 }, .{ 15, 17, 21 },
        .{ 18, 20, 0 },  .{ 19, 21, 1 },  .{ 0, 6, 14 },   .{ 1, 7, 15 },
    };
    for (cross_cliques) |q| {
        adj[q[0]][q[1]] = true;
        adj[q[1]][q[0]] = true;
        adj[q[0]][q[2]] = true;
        adj[q[2]][q[0]] = true;
        adj[q[1]][q[2]] = true;
        adj[q[2]][q[1]] = true;
    }
    for (0..24) |i| for (i + 1..24) |j| if (adj[i][j] or adj[j][i]) {
        _ = try m.addConstraint(
            &.{ .{ .variable = i, .coefficient = 1 }, .{ .variable = j, .coefficient = 1 } },
            -ex.model.inf,
            1,
        );
    };
    return m;
}

/// 2. ConfPack20: 20-binary conflict set-packing + side knapsack constraint.
fn buildConfPack20(g: A) !ex.Model {
    var m = ex.Model.init(g);
    errdefer m.deinit();
    const profit = [_]f64{ 17, 15, 19, 14, 18, 16, 15, 19, 17, 14, 16, 18, 15, 17, 19, 14, 18, 16, 15, 17 };
    const weight = [_]f64{ 7, 6, 8, 5, 7, 6, 6, 8, 7, 5, 6, 7, 5, 7, 8, 5, 7, 6, 6, 7 };
    for (profit) |p| _ = try m.addBinary(-p);
    for (0..5) |b| {
        const base = b * 4;
        for (0..4) |i| for (i + 1..4) |j| {
            _ = try m.addConstraint(&.{ .{ .variable = base + i, .coefficient = 1 }, .{ .variable = base + j, .coefficient = 1 } }, -ex.model.inf, 1);
        };
    }
    const extra_edges = [_][2]usize{
        .{ 0, 4 },   .{ 1, 5 },   .{ 2, 8 },  .{ 3, 9 },  .{ 4, 8 },   .{ 5, 9 },
        .{ 6, 12 },  .{ 7, 13 },  .{ 8, 12 }, .{ 9, 13 }, .{ 10, 16 }, .{ 11, 17 },
        .{ 12, 16 }, .{ 13, 17 }, .{ 14, 0 }, .{ 15, 1 },
    };
    for (extra_edges) |e| {
        _ = try m.addConstraint(&.{ .{ .variable = e[0], .coefficient = 1 }, .{ .variable = e[1], .coefficient = 1 } }, -ex.model.inf, 1);
    }
    var knap: [20]ex.model.Term = undefined;
    for (0..20) |i| knap[i] = .{ .variable = i, .coefficient = weight[i] };
    _ = try m.addConstraint(&knap, -ex.model.inf, 27);
    return m;
}

/// 3. NetDes24: 12-facility x 4-commodity Capacitated Fixed-Charge Network Design (60 vars).
/// Tight aggregate row `sum_{c=0..3} q_{i,c} <= (sum_c u_{i,c}) * y_i` CANNOT be tightened at all
/// by 1-row `exact_coeff_tighten` (`ct=0/0`), whereas `exact_implied_bounds` disaggregates all
/// 48 individual VUB facets `q_{i,c} <= u_{i,c} * y_i`!
fn buildNetDes24(g: A) !ex.Model {
    var m = ex.Model.init(g);
    errdefer m.deinit();
    const NF = 12;
    const NC = 4;
    for (0..NF) |i| {
        const fc: f64 = @floatFromInt(45 + ((i * 11 + 5) % 23));
        _ = try m.addBinary(fc); // 0..11: y_i
    }
    var u_cap: [NF][NC]f64 = undefined;
    for (0..NC) |c| {
        for (0..NF) |i| {
            const cap: f64 = @floatFromInt(4 + ((i * 3 + c * 5) % 5)); // 4..8
            u_cap[i][c] = cap;
            const cost: f64 = @floatFromInt(2 + ((i + c * 2) % 4));
            _ = try m.addVar(0, cap, cost); // 12 + c*NF + i
        }
    }
    // Tight aggregate capacity per facility: sum_c q_{i,c} - (sum_c u_{i,c}) * y_i <= 0
    for (0..NF) |i| {
        var sum_u: f64 = 0;
        var terms: [NC + 1]ex.model.Term = undefined;
        for (0..NC) |c| {
            sum_u += u_cap[i][c];
            terms[c] = .{ .variable = NF + c * NF + i, .coefficient = 1 };
        }
        terms[NC] = .{ .variable = i, .coefficient = -sum_u };
        _ = try m.addConstraint(&terms, -ex.model.inf, 0);
    }
    // Commodity demand rows (each commodity has uneven demand across 2 overlapping zones):
    const dems = [NC][2]f64{ .{ 20, 18 }, .{ 14, 19 }, .{ 18, 13 }, .{ 15, 20 } };
    for (0..NC) |c| {
        var z0: [7]ex.model.Term = undefined;
        for (0..7) |k| z0[k] = .{ .variable = NF + c * NF + k, .coefficient = 1 };
        _ = try m.addConstraint(&z0, dems[c][0], ex.model.inf);

        var z1: [7]ex.model.Term = undefined;
        for (0..7) |k| z1[k] = .{ .variable = NF + c * NF + (5 + k), .coefficient = 1 };
        _ = try m.addConstraint(&z1, dems[c][1], ex.model.inf);
    }
    return m;
}

/// 4. Canonical v0.1.8 BigMFac14.
fn buildBigMFac14(g: A) !ex.Model {
    const N = 14;
    var m = ex.Model.init(g);
    errdefer m.deinit();
    var u_cap: [N]i32 = undefined;
    for (0..N) |i| {
        u_cap[i] = @intCast(12 + ((i * 5 + 3) % 11));
        _ = try m.addBinary(@floatFromInt(35 + ((i * 13 + 7) % 29)));
    }
    for (0..N) |i| _ = try m.addVar(0, @floatFromInt(u_cap[i]), @floatFromInt(2 + (i % 4)));
    for (0..N) |i| {
        const loose_m: f64 = @floatFromInt(u_cap[i] * 4);
        _ = try m.addConstraint(&.{ .{ .variable = N + i, .coefficient = 1 }, .{ .variable = i, .coefficient = -loose_m } }, -ex.model.inf, 0);
    }
    const demands = [3]i32{ 58, 62, 54 };
    for (0..3) |r| {
        var terms: std.ArrayList(ex.model.Term) = .empty;
        defer terms.deinit(g);
        for (0..N) |i| {
            const in_r = (r == 0 and i < 7) or (r == 1 and i >= 4 and i < 11) or (r == 2 and i >= 7);
            if (in_r) try terms.append(g, .{ .variable = N + i, .coefficient = 1 });
        }
        _ = try m.addConstraint(terms.items, @floatFromInt(demands[r]), ex.model.inf);
    }
    return m;
}

/// 5. Canonical v0.1.7/v0.1.8 LotSize16.
fn buildLotSize16(g: A) !ex.Model {
    const T = 16;
    var m = ex.Model.init(g);
    errdefer m.deinit();
    var demand: [T]i32 = undefined;
    var cap: [T]i32 = undefined;
    var total_demand: i32 = 0;
    for (0..T) |t| {
        demand[t] = @intCast(11 + ((t * 7 + 3) % 13));
        cap[t] = @intCast(36 + ((t * 5) % 9));
        total_demand += demand[t];
    }
    for (0..T) |t| _ = try m.addBinary(@floatFromInt(48 + ((t * 11) % 23)));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(cap[t]), @floatFromInt(2 + (t % 3)));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(total_demand), @floatFromInt(2 + ((t + 1) % 2)));
    for (0..T) |t| {
        const y_t = t;
        const q_t = T + t;
        const s_t = 2 * T + t;
        _ = try m.addConstraint(&.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = y_t, .coefficient = -@as(f64, @floatFromInt(cap[t])) } }, -ex.model.inf, 0);
        if (t == 0) {
            _ = try m.addConstraint(&.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = s_t, .coefficient = -1 } }, @floatFromInt(demand[t]), @floatFromInt(demand[t]));
        } else {
            const s_prev = 2 * T + (t - 1);
            _ = try m.addConstraint(&.{ .{ .variable = s_prev, .coefficient = 1 }, .{ .variable = q_t, .coefficient = 1 }, .{ .variable = s_t, .coefficient = -1 } }, @floatFromInt(demand[t]), @floatFromInt(demand[t]));
            _ = try m.addConstraint(&.{ .{ .variable = s_prev, .coefficient = 1 }, .{ .variable = y_t, .coefficient = @floatFromInt(cap[t]) } }, @floatFromInt(demand[t]), ex.model.inf);
            if (t + 1 < T) {
                _ = try m.addConstraint(&.{ .{ .variable = s_prev, .coefficient = 1 }, .{ .variable = y_t, .coefficient = @floatFromInt(cap[t]) }, .{ .variable = y_t + 1, .coefficient = @floatFromInt(cap[t + 1]) } }, @floatFromInt(demand[t] + demand[t + 1]), ex.model.inf);
            }
        }
    }
    return m;
}

/// 6. Canonical v0.1.7/v0.1.8 GAP3x10.
fn buildGap3x10(g: A) !ex.Model {
    const M = 3;
    const J = 10;
    var m = ex.Model.init(g);
    errdefer m.deinit();
    var req: [M][J]i32 = undefined;
    const caps = [M]i32{ 33, 34, 32 };
    for (0..M) |mi| for (0..J) |ji| {
        req[mi][ji] = @intCast(7 + ((mi * 5 + ji * 4) % 9));
        const cost: i32 = @intCast(28 - req[mi][ji] + @as(i32, @intCast((mi * 3 + ji * 7) % 6)));
        _ = try m.addBinary(@floatFromInt(cost));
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
    return m;
}

/// 7. Canonical K8 e-graph extraction (honest neutral/overhead check).
fn buildK8(g: A) !ex.Model {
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

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.9 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});
    try out.print("Legend: cg=edges/cuts/propagated_fix+cut, ib=relations/cuts/propagated_bnd+cut\n", .{});

    // 1. MaxIndSet24
    {
        var m = try buildMaxIndSet24(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "MaxIndSet24 default (v0.1.8)", r_def);
        try printRow(out, "MaxIndSet24 exact_conflict_clique", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true }, r_def.obj, 5));
        try printRow(out, "MaxIndSet24 cg + heur + rc_fix", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true, .exact_primal_heuristic = true, .exact_rc_fix = true }, r_def.obj, 5));
    }

    // 2. ConfPack20
    {
        var m = try buildConfPack20(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "ConfPack20 default (v0.1.8)", r_def);
        try printRow(out, "ConfPack20 exact_conflict_clique", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true }, r_def.obj, 5));
        try printRow(out, "ConfPack20 cg + cover + rc_fix", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true, .exact_cover = true, .exact_rc_fix = true }, r_def.obj, 5));
    }

    // 3. NetDes24
    {
        var m = try buildNetDes24(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "NetDes24 default (v0.1.8)", r_def);
        try printRow(out, "NetDes24 exact_coeff_tighten (v0.1.8)", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_coeff_tighten = true }, r_def.obj, 5));
        try printRow(out, "NetDes24 exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true }, r_def.obj, 5));
        try printRow(out, "NetDes24 ib + cg + ct", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_implied_bounds = true, .exact_conflict_clique = true }, r_def.obj, 5));
    }

    // 4. Canonical BigMFac14
    {
        var m = try buildBigMFac14(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "BigMFac14 default (v0.1.8)", r_def);
        try printRow(out, "BigMFac14 exact_coeff_tighten (v0.1.8)", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_coeff_tighten = true }, r_def.obj, 5));
        try printRow(out, "BigMFac14 exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true }, r_def.obj, 5));
        try printRow(out, "BigMFac14 ct + exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_implied_bounds = true }, r_def.obj, 5));
    }

    // 5. Canonical LotSize16
    {
        var m = try buildLotSize16(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "LotSize16 default (v0.1.8)", r_def);
        try printRow(out, "LotSize16 exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true }, r_def.obj, 5));
        try printRow(out, "LotSize16 ct+heur+rc+rel (v0.1.8)", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, r_def.obj, 5));
        try printRow(out, "LotSize16 ib+ct+heur+rc+rel", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, r_def.obj, 5));
    }

    // 6. Canonical GAP3x10
    {
        var m = try buildGap3x10(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "GAP3x10 default (v0.1.8)", r_def);
        try printRow(out, "GAP3x10 exact_conflict_clique", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true }, r_def.obj, 5));
        try printRow(out, "GAP3x10 cg + exact_rc_fix", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true, .exact_rc_fix = true }, r_def.obj, 5));
        try printRow(out, "GAP3x10 exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true }, r_def.obj, 5));
    }

    // 7. Canonical K8 (honest overhead/win check)
    {
        var m = try buildK8(g);
        defer m.deinit();
        const r_def = try medianMs(io, &m, .{ .max_nodes = 50000 }, null, 5);
        try printRow(out, "K8 default (v0.1.8)", r_def);
        try printRow(out, "K8 exact_conflict_clique", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_conflict_clique = true }, r_def.obj, 5));
        try printRow(out, "K8 exact_implied_bounds", try medianMs(io, &m, .{ .max_nodes = 50000, .exact_implied_bounds = true }, r_def.obj, 5));
    }

    try out.flush();
}
