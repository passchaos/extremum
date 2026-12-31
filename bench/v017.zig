//! Paired v0.1.7 measurements for checked exact-rational 1-row MIR / c-MIR cuts (`exact_mir`)
//! and checked exact-rational reduced-cost variable fixing (`exact_rc_fix`) across:
//! - Multi-period Capacitated Lot-Sizing (`LotSize12`, `LotSize16`): continuous inventory + production + binary setups
//! - Modular General-Integer Capacity Expansion (`CapExp14`): general integers + binary switches + continuous shortage
//! - Reduced-Cost Binary Facility / Packing (`RcPack22`): wide reduced-cost dispersion + tight packing core
//! - Generalized Assignment (`GAP3x10`)
//! - `K8` cyclic DAG extraction (honest overhead disclosure on pure big-M ordering)
//! - `DagSched16` disjunctive DAG scheduling
//! Honest reporting: includes both speedups/node-cuts AND neutral/slower cases! CPU-only.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;

const BenchInstance = struct {
    model: ex.Model,
    oracle_obj: f64,
};

fn buildLotSizing(g: A, comptime T: usize) !BenchInstance {
    comptime std.debug.assert(T >= 4 and T <= 20);
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var demand: [T]i32 = undefined;
    var cap: [T]i32 = undefined;
    var setup_cost: [T]i32 = undefined;
    var prod_cost: [T]i32 = undefined;
    var hold_cost: [T]i32 = undefined;
    var total_demand: i32 = 0;

    for (0..T) |t| {
        demand[t] = @intCast(11 + ((t * 7 + 3) % 13)); // 11..23
        cap[t] = @intCast(36 + ((t * 5) % 9)); // 36..44 (> single demand, < 2-3 periods combined)
        setup_cost[t] = @intCast(48 + ((t * 11) % 23));
        prod_cost[t] = @intCast(2 + (t % 3));
        hold_cost[t] = @intCast(2 + ((t + 1) % 2));
        total_demand += demand[t];
    }

    // Variables per period t:
    //   y_t in {0, 1}        (index t): setup binary
    //   q_t in [0, cap[t]]   (index T + t): continuous production
    //   s_t in [0, total_d]  (index 2*T + t): continuous end-of-period inventory
    for (0..T) |t| _ = try m.addBinary(@floatFromInt(setup_cost[t]));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(cap[t]), @floatFromInt(prod_cost[t]));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(total_demand), @floatFromInt(hold_cost[t]));

    for (0..T) |t| {
        const y_t = t;
        const q_t = T + t;
        const s_t = 2 * T + t;
        // Variable upper bound: q_t - cap[t] * y_t <= 0
        _ = try m.addConstraint(
            &.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = y_t, .coefficient = -@as(f64, @floatFromInt(cap[t])) } },
            -ex.model.inf,
            0,
        );
        // Inventory flow balance: s_{t-1} + q_t - s_t == demand[t]
        if (t == 0) {
            _ = try m.addConstraint(
                &.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = s_t, .coefficient = -1 } },
                @floatFromInt(demand[t]),
                @floatFromInt(demand[t]),
            );
        } else {
            const s_prev = 2 * T + (t - 1);
            _ = try m.addConstraint(
                &.{
                    .{ .variable = s_prev, .coefficient = 1 },
                    .{ .variable = q_t, .coefficient = 1 },
                    .{ .variable = s_t, .coefficient = -1 },
                },
                @floatFromInt(demand[t]),
                @floatFromInt(demand[t]),
            );
        }
        // Cumulative flow-cover / residual demand inequality (standard valid lot-sizing formulation row
        // where 1-row c-MIR derives tight mixed continuous-binary facets!):
        // s_{t-1} + cap[t]*y_t >= demand[t] (for t > 0) and for 2-period window s_{t-1} + cap[t]*y_t + cap[t+1]*y_{t+1} >= demand[t] + demand[t+1]
        if (t > 0) {
            const s_prev = 2 * T + (t - 1);
            _ = try m.addConstraint(
                &.{
                    .{ .variable = s_prev, .coefficient = 1 },
                    .{ .variable = y_t, .coefficient = @floatFromInt(cap[t]) },
                },
                @floatFromInt(demand[t]),
                ex.model.inf,
            );
            if (t + 1 < T) {
                _ = try m.addConstraint(
                    &.{
                        .{ .variable = s_prev, .coefficient = 1 },
                        .{ .variable = y_t, .coefficient = @floatFromInt(cap[t]) },
                        .{ .variable = y_t + 1, .coefficient = @floatFromInt(cap[t + 1]) },
                    },
                    @floatFromInt(demand[t] + demand[t + 1]),
                    ex.model.inf,
                );
            }
        }
    }

    // Exact integer-inventory DP oracle (since demands and capacities are integers,
    // extreme points of the continuous (q, s) LP for any fixed binary y are integral!):
    const max_inv: usize = @intCast(total_demand);
    const inf_cost: i64 = std.math.maxInt(i64) / 4;
    const dp = try g.alloc(i64, max_inv + 1);
    defer g.free(dp);
    const next_dp = try g.alloc(i64, max_inv + 1);
    defer g.free(next_dp);
    @memset(dp, inf_cost);
    dp[0] = 0;

    for (0..T) |t| {
        @memset(next_dp, inf_cost);
        const d_t = demand[t];
        const c_t = cap[t];
        for (0..max_inv + 1) |s_prev_u| {
            const base = dp[s_prev_u];
            if (base >= inf_cost) continue;
            const s_prev: i32 = @intCast(s_prev_u);
            // Option 0: y_t = 0, q_t = 0
            if (s_prev >= d_t) {
                const s_now: usize = @intCast(s_prev - d_t);
                const cost_now = base + @as(i64, hold_cost[t]) * @as(i64, @intCast(s_now));
                if (cost_now < next_dp[s_now]) next_dp[s_now] = cost_now;
            }
            // Option 1: y_t = 1, q_t in max(0, d_t - s_prev) .. c_t
            const q_min: usize = @intCast(@max(0, d_t - s_prev));
            const q_max: usize = @intCast(c_t);
            if (q_min <= q_max) {
                for (q_min..q_max + 1) |q_u| {
                    const s_now_i = s_prev + @as(i32, @intCast(q_u)) - d_t;
                    if (s_now_i < 0 or s_now_i > total_demand) continue;
                    const s_now: usize = @intCast(s_now_i);
                    const cost_now = base + @as(i64, setup_cost[t]) +
                        @as(i64, prod_cost[t]) * @as(i64, @intCast(q_u)) +
                        @as(i64, hold_cost[t]) * @as(i64, @intCast(s_now));
                    if (cost_now < next_dp[s_now]) next_dp[s_now] = cost_now;
                }
            }
        }
        @memcpy(dp, next_dp);
    }
    var best: i64 = inf_cost;
    for (dp) |v| best = @min(best, v);
    return .{ .model = m, .oracle_obj = @floatFromInt(best) };
}

fn buildCapExpansion14(g: A) !BenchInstance {
    // 6 general-integer modular capacity banks z_0..z_5 in [0, 3] +
    // 8 binary customer premium contracts b_0..b_7 in {0, 1} +
    // 3 continuous shortage slacks s_0..s_2 in [0, 60] (17 variables total):
    // Tests general-integer c-MIR + general-integer & binary reduced-cost fixing!
    const NZ = 6;
    const NB = 8;
    const NS = 3;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    const z_cost = [NZ]i32{ 19, 23, 27, 31, 34, 38 };
    const z_cap1 = [NZ]i32{ 11, 13, 15, 17, 18, 21 };
    const z_cap2 = [NZ]i32{ 14, 11, 16, 15, 20, 19 };
    const z_cap3 = [NZ]i32{ 12, 15, 13, 19, 17, 22 };

    const b_rev = [NB]i32{ -16, -18, -15, -21, -14, -19, -12, -9 };
    const b_req1 = [NB]i32{ 7, 8, 6, 9, 5, 8, 7, 6 };
    const b_req2 = [NB]i32{ 6, 9, 7, 8, 6, 7, 8, 5 };
    const b_req3 = [NB]i32{ 8, 7, 6, 9, 7, 8, 6, 7 };

    const s_pen = [NS]i32{ 4, 4, 4 };
    const base_req = [NS]i32{ 33, 35, 34 };

    for (0..NZ) |k| _ = try m.addInteger(0, 3, @floatFromInt(z_cost[k]));
    for (0..NB) |i| _ = try m.addBinary(@floatFromInt(b_rev[i]));
    for (0..NS) |r| _ = try m.addVar(0, 80, @floatFromInt(s_pen[r]));

    // 3 regional capacity rows: sum_k cap_{r,k} * z_k + s_r - sum_i req_{r,i} * b_i >= base_req[r]
    const z_caps = [NS][NZ]i32{ z_cap1, z_cap2, z_cap3 };
    const b_reqs = [NS][NB]i32{ b_req1, b_req2, b_req3 };
    for (0..NS) |r| {
        var terms: [NZ + NB + 1]ex.model.Term = undefined;
        for (0..NZ) |k| terms[k] = .{ .variable = k, .coefficient = @floatFromInt(z_caps[r][k]) };
        for (0..NB) |i| terms[NZ + i] = .{ .variable = NZ + i, .coefficient = -@as(f64, @floatFromInt(b_reqs[r][i])) };
        terms[NZ + NB] = .{ .variable = NZ + NB + r, .coefficient = 1 };
        _ = try m.addConstraint(&terms, @floatFromInt(base_req[r]), ex.model.inf);
    }

    // Exact brute-force oracle over 4^6 * 2^8 = 4096 * 256 = 1,048,576 integer assignments!
    var best: i64 = std.math.maxInt(i64);
    for (0..4096) |z_code_raw| {
        var zc = z_code_raw;
        var z_val: [NZ]i32 = undefined;
        var z_obj: i64 = 0;
        var cap_sum = [NS]i32{ 0, 0, 0 };
        for (0..NZ) |k| {
            const zk: i32 = @intCast(zc & 3);
            zc >>= 2;
            z_val[k] = zk;
            z_obj += @as(i64, z_cost[k]) * zk;
            cap_sum[0] += z_cap1[k] * zk;
            cap_sum[1] += z_cap2[k] * zk;
            cap_sum[2] += z_cap3[k] * zk;
        }
        for (0..256) |b_mask| {
            var obj = z_obj;
            var need = base_req;
            for (0..NB) |i| if (((b_mask >> @as(u3, @intCast(i))) & 1) != 0) {
                obj += b_rev[i];
                need[0] += b_req1[i];
                need[1] += b_req2[i];
                need[2] += b_req3[i];
            };
            var ok = true;
            for (0..NS) |r| {
                const deficit = @max(0, need[r] - cap_sum[r]);
                if (deficit > 80) {
                    ok = false;
                    break;
                }
                obj += @as(i64, s_pen[r]) * deficit;
            }
            if (ok and obj < best) best = obj;
        }
    }
    return .{ .model = m, .oracle_obj = @floatFromInt(best) };
}

fn buildRcPack22(g: A) !BenchInstance {
    // 22 binary variables with 3 tight knapsack constraints + dispersed reduced costs:
    // Root LP + incumbent allows `exact_rc_fix` to fix suboptimal outer binaries right at the root!
    const N = 22;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var profits: [N]i32 = undefined;
    var w1: [N]i32 = undefined;
    var w2: [N]i32 = undefined;
    for (0..N) |i| {
        w1[i] = @intCast(8 + ((i * 5 + 2) % 11));
        w2[i] = @intCast(7 + ((i * 3 + 4) % 10));
        // First 12 items have strong value-to-weight ratio; items 12..21 have weaker ratio (positive RC at root!)
        const bonus: i32 = if (i < 12) @intCast(14 + (i % 5)) else @intCast(2 + (i % 4));
        profits[i] = @divTrunc(w1[i] + w2[i], 2) + bonus;
        _ = try m.addBinary(@floatFromInt(-profits[i]));
    }
    const cap1: i32 = 58;
    const cap2: i32 = 55;
    var t1: [N]ex.model.Term = undefined;
    var t2: [N]ex.model.Term = undefined;
    for (0..N) |i| {
        t1[i] = .{ .variable = i, .coefficient = @floatFromInt(w1[i]) };
        t2[i] = .{ .variable = i, .coefficient = @floatFromInt(w2[i]) };
    }
    _ = try m.addConstraint(&t1, -ex.model.inf, @floatFromInt(cap1));
    _ = try m.addConstraint(&t2, -ex.model.inf, @floatFromInt(cap2));

    var best: i32 = 0;
    for (0..(@as(usize, 1) << N)) |mask| {
        var s1: i32 = 0;
        var s2: i32 = 0;
        var p: i32 = 0;
        for (0..N) |i| if (((mask >> @as(u5, @intCast(i))) & 1) != 0) {
            s1 += w1[i];
            s2 += w2[i];
            if (s1 > cap1 or s2 > cap2) break;
            p += profits[i];
        } else {};
        if (s1 <= cap1 and s2 <= cap2 and p > best) best = p;
    }
    return .{ .model = m, .oracle_obj = @floatFromInt(-best) };
}

fn buildGap3x10(g: A) !BenchInstance {
    const M = 3;
    const J = 10;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var cost: [M][J]i32 = undefined;
    var req: [M][J]i32 = undefined;
    const caps = [M]i32{ 33, 34, 32 };
    for (0..M) |mi| for (0..J) |ji| {
        req[mi][ji] = @intCast(7 + ((mi * 5 + ji * 4) % 9));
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
    mir_adm: usize,
    mir_node: usize,
    rc_fixed: usize,
    rc_tight: usize,
    rc_cut: usize,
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
        .mir_adm = 0,
        .mir_node = 0,
        .rc_fixed = 0,
        .rc_tight = 0,
        .rc_cut = 0,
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
        last.mir_adm = s.exact_mir_stats.admitted;
        last.mir_node = s.exact_mir_stats.node_admitted;
        last.rc_fixed = s.exact_rc_fix_stats.fixed_variables;
        last.rc_tight = s.exact_rc_fix_stats.tightened_bounds;
        last.rc_cut = s.exact_rc_fix_stats.cutoff_calls;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    last.p50_ms = samples[n / 2];
    last.min_ms = samples[0];
    last.max_ms = samples[n - 1];
    return last;
}

fn printRow(out: *std.Io.Writer, name: []const u8, r: RunStats) !void {
    try out.print(
        "{s:<34} p50={d:.3}ms ({d:.3}..{d:.3}) nodes={d} cuts={d} mir={d}(nd={d}) rc_fix={d}/bnd={d}/cut={d}\n",
        .{ name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.mir_adm, r.mir_node, r.rc_fixed, r.rc_tight, r.rc_cut },
    );
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.7 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});
    try out.flush();

    // 1. Capacitated Lot-Sizing (LotSize12, LotSize16)
    inline for (.{ 12, 16 }) |nper| {
        var inst = try buildLotSizing(g, nper);
        defer inst.model.deinit();
        var lbuf: [6][36]u8 = undefined;
        const p0 = try std.fmt.bufPrint(&lbuf[0], "LotSize{d} default (v0.1.6)", .{nper});
        const p1 = try std.fmt.bufPrint(&lbuf[1], "LotSize{d} no-cuts baseline", .{nper});
        const p2 = try std.fmt.bufPrint(&lbuf[2], "LotSize{d} exact_mir (root)", .{nper});
        const p3 = try std.fmt.bufPrint(&lbuf[3], "LotSize{d} exact_rc_fix", .{nper});
        const p4 = try std.fmt.bufPrint(&lbuf[4], "LotSize{d} default + mir + rc_fix", .{nper});
        const p5 = try std.fmt.bufPrint(&lbuf[5], "LotSize{d} mir(d2)+rc_fix+rel", .{nper});
        try printRow(out, p0, try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, p1, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false }, inst.oracle_obj, 5));
        try printRow(out, p2, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false, .exact_mir = true }, inst.oracle_obj, 5));
        try printRow(out, p3, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, p4, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, p5, try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_mir_node_max_depth = 2, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 2. Modular General-Integer Capacity Expansion (CapExp14)
    {
        var inst = try buildCapExpansion14(g);
        defer inst.model.deinit();
        try printRow(out, "CapExp14 default (v0.1.6)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 no-cuts baseline", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 exact_mir (root)", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .cuts = false, .exact_mir = true }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 exact_rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 mir + rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 mir(d2)+rc_fix+rel", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_mir_node_max_depth = 2, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 3. Reduced-Cost Binary Packing (RcPack22)
    {
        var inst = try buildRcPack22(g);
        defer inst.model.deinit();
        try printRow(out, "RcPack22 default (v0.1.6)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "RcPack22 exact_rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "RcPack22 exact_mir", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true }, inst.oracle_obj, 5));
        try printRow(out, "RcPack22 rc_fix + cover + mir", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true, .exact_cover = true, .exact_mir = true }, inst.oracle_obj, 5));
    }

    // 4. Generalized Assignment (GAP3x10)
    {
        var inst = try buildGap3x10(g);
        defer inst.model.deinit();
        try printRow(out, "GAP3x10 default (v0.1.6)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 exact_rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 exact_mir", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 mir+rc_fix+cov+rel", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_rc_fix = true, .exact_cover = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 5. K8 cyclic DAG extraction (honest overhead check)
    {
        var m = try k8(g);
        defer m.deinit();
        try printRow(out, "K8 default (v0.1.6)", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000 }, 7.5, 5));
        try printRow(out, "K8 exact_mir", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_mir = true }, 7.5, 5));
        try printRow(out, "K8 exact_rc_fix", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_rc_fix = true }, 7.5, 5));
        try printRow(out, "K8 mir + rc_fix + pseudocost", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_mir = true, .exact_rc_fix = true, .branching = .pseudocost }, 7.5, 5));
    }

    // 6. DagSched16 binary DAG scheduling
    {
        var inst = try buildBinaryDagScheduling(g, 16);
        defer inst.model.deinit();
        try printRow(out, "DagSched16 default (v0.1.6)", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 exact_mir", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000, .exact_mir = true }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 exact_rc_fix", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 pre+mir+rc_fix+rel", try medianMs(io, &inst.model, .{ .exact_presolve = true, .exact_mir = true, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
    }
}
