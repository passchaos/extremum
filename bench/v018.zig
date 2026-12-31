//! Paired v0.1.8 measurements for checked exact-rational 0-1 coefficient tightening
//! (`exact_coeff_tighten`) and zero-tolerance exact-rational certified primal heuristics
//! (`exact_primal_heuristic`) across:
//! - Loose big-M Fixed-Charge Facility Network (`BigMFac14`): `q_i - 4*u_i*y_i <= 0`
//! - Loose big-M Capacitated Lot-Sizing (`BigMLot14`): `q_t - total_demand*y_t <= 0` with `q_t in [0, cap[t]]`
//! - Standard v0.1.7 Capacitated Lot-Sizing (`LotSize12`, `LotSize16`): root-incumbent-absent models unlocking `exact_rc_fix`
//! - Generalized Assignment (`GAP3x10`): `exact_primal_heuristic` + `exact_rc_fix`
//! - Reduced-Cost Binary Packing (`RcPack22`)
//! - Standard v0.1.7 Disjunctive DAG Scheduling (`DagSched16`) & Continuous-Start Loose big-M (`ContDag16`)
//! - Modular Capacity Expansion (`CapExp14`) & `K8` cyclic DAG extraction (honest overhead disclosure)
//! Honest reporting: includes both speedups/node-cuts AND neutral/slower cases! CPU-only.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;

const BenchInstance = struct {
    model: ex.Model,
    oracle_obj: f64,
};

fn buildLotSizing(g: A, comptime T: usize, loose_big_m: bool) !BenchInstance {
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
        demand[t] = @intCast(11 + ((t * 7 + 3) % 13));
        cap[t] = @intCast(36 + ((t * 5) % 9));
        setup_cost[t] = @intCast(48 + ((t * 11) % 23));
        prod_cost[t] = @intCast(2 + (t % 3));
        hold_cost[t] = @intCast(2 + ((t + 1) % 2));
        total_demand += demand[t];
    }

    for (0..T) |t| _ = try m.addBinary(@floatFromInt(setup_cost[t]));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(cap[t]), @floatFromInt(prod_cost[t]));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(total_demand), @floatFromInt(hold_cost[t]));

    for (0..T) |t| {
        const y_t = t;
        const q_t = T + t;
        const s_t = 2 * T + t;
        const vub_m: f64 = if (loose_big_m) @floatFromInt(total_demand) else @floatFromInt(cap[t]);
        _ = try m.addConstraint(
            &.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = y_t, .coefficient = -vub_m } },
            -ex.model.inf,
            0,
        );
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
            if (s_prev >= d_t) {
                const s_now: usize = @intCast(s_prev - d_t);
                const cost_now = base + @as(i64, hold_cost[t]) * @as(i64, @intCast(s_now));
                if (cost_now < next_dp[s_now]) next_dp[s_now] = cost_now;
            }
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

fn buildBigMFacility14(g: A) !BenchInstance {
    const N = 14;
    var m = ex.Model.init(g);
    errdefer m.deinit();

    var fixed_cost: [N]i32 = undefined;
    var unit_cost: [N]i32 = undefined;
    var u_cap: [N]i32 = undefined;
    for (0..N) |i| {
        u_cap[i] = @intCast(12 + ((i * 5 + 3) % 11));
        fixed_cost[i] = @intCast(35 + ((i * 13 + 7) % 29));
        unit_cost[i] = @intCast(2 + (i % 4));
        _ = try m.addBinary(@floatFromInt(fixed_cost[i]));
    }
    for (0..N) |i| _ = try m.addVar(0, @floatFromInt(u_cap[i]), @floatFromInt(unit_cost[i]));

    for (0..N) |i| {
        const loose_m: f64 = @floatFromInt(u_cap[i] * 4);
        _ = try m.addConstraint(
            &.{ .{ .variable = N + i, .coefficient = 1 }, .{ .variable = i, .coefficient = -loose_m } },
            -ex.model.inf,
            0,
        );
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

    var best: i64 = std.math.maxInt(i64);
    for (0..(@as(usize, 1) << N)) |mask| {
        var fcost: i64 = 0;
        var cap0: i32 = 0;
        var cap01: i32 = 0;
        var cap12: i32 = 0;
        var cap2: i32 = 0;
        for (0..N) |i| if (((mask >> @as(u4, @intCast(i))) & 1) != 0) {
            fcost += fixed_cost[i];
            if (i < 4) cap0 += u_cap[i] else if (i < 7) cap01 += u_cap[i] else if (i < 11) cap12 += u_cap[i] else cap2 += u_cap[i];
        };
        if (fcost >= best) continue;
        if (cap0 + cap01 < demands[0] or cap01 + cap12 < demands[1] or cap12 + cap2 < demands[2]) continue;
        if (cap0 + cap01 + cap12 + cap2 < demands[0] + demands[2]) continue;
        const evalGroup = struct {
            fn minCost(msk: usize, lo: usize, hi: usize, need: i32, u: *const [N]i32, c: *const [N]i32) i64 {
                if (need <= 0) return 0;
                var idxs: [4]usize = undefined;
                var k: usize = 0;
                for (lo..hi) |i| if (((msk >> @as(u4, @intCast(i))) & 1) != 0) {
                    idxs[k] = i;
                    k += 1;
                };
                for (1..k) |a| {
                    const key = idxs[a];
                    var b: usize = a;
                    while (b > 0 and c[idxs[b - 1]] > c[key]) : (b -= 1) idxs[b] = idxs[b - 1];
                    idxs[b] = key;
                }
                var rem = need;
                var cost: i64 = 0;
                for (idxs[0..k]) |i| {
                    const take = @min(rem, u[i]);
                    cost += @as(i64, take) * c[i];
                    rem -= take;
                    if (rem == 0) break;
                }
                return if (rem == 0) cost else std.math.maxInt(i64) / 4;
            }
        }.minCost;
        const x01_lo = @max(0, demands[0] - cap0);
        const x12_lo = @max(0, demands[2] - cap2);
        var x01 = x01_lo;
        while (x01 <= cap01) : (x01 += 1) {
            const x0 = @max(0, demands[0] - x01);
            const c0 = evalGroup(mask, 0, 4, x0, &u_cap, &unit_cost);
            const c01 = evalGroup(mask, 4, 7, x01, &u_cap, &unit_cost);
            const x12_start = @max(x12_lo, demands[1] - x01);
            if (x12_start > cap12) continue;
            var x12 = x12_start;
            while (x12 <= cap12) : (x12 += 1) {
                const x2 = @max(0, demands[2] - x12);
                const tot = fcost + c0 + c01 + evalGroup(mask, 7, 11, x12, &u_cap, &unit_cost) + evalGroup(mask, 11, 14, x2, &u_cap, &unit_cost);
                if (tot < best) best = tot;
            }
        }
    }
    return .{ .model = m, .oracle_obj = @floatFromInt(best) };
}

fn buildDagScheduling(g: A, comptime ntasks: usize, continuous_starts: bool) !BenchInstance {
    comptime std.debug.assert(ntasks >= 4 and ntasks <= 16 and ntasks % 2 == 0);
    var durations: [ntasks]i32 = undefined;
    var horizon: i32 = 0;
    for (0..ntasks) |i| {
        durations[i] = @intCast(((i * 5 + 3) % 7) + 2);
        horizon += durations[i];
    }
    const big_m: f64 = if (continuous_starts) @floatFromInt(horizon * 4) else @floatFromInt(horizon + 10);
    const box_hi: f64 = if (continuous_starts) @floatFromInt(horizon) else @floatFromInt(horizon * 2);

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
    for (0..ntasks) |_| {
        _ = if (continuous_starts) try m.addVar(0, box_hi, 0) else try m.addInteger(0, box_hi, 0);
    }
    const makespan = if (continuous_starts) try m.addVar(0, box_hi, 1) else try m.addInteger(0, box_hi, 1);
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

fn buildCapExpansion14(g: A) !BenchInstance {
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
    const z_caps = [NS][NZ]i32{ z_cap1, z_cap2, z_cap3 };
    const b_reqs = [NS][NB]i32{ b_req1, b_req2, b_req3 };
    for (0..NS) |r| {
        var terms: [NZ + NB + 1]ex.model.Term = undefined;
        for (0..NZ) |k| terms[k] = .{ .variable = k, .coefficient = @floatFromInt(z_caps[r][k]) };
        for (0..NB) |i| terms[NZ + i] = .{ .variable = NZ + i, .coefficient = -@as(f64, @floatFromInt(b_reqs[r][i])) };
        terms[NZ + NB] = .{ .variable = NZ + NB + r, .coefficient = 1 };
        _ = try m.addConstraint(&terms, @floatFromInt(base_req[r]), ex.model.inf);
    }
    var best: i64 = std.math.maxInt(i64);
    for (0..4096) |z_code_raw| {
        var zc = z_code_raw;
        var z_obj: i64 = 0;
        var cap_sum = [NS]i32{ 0, 0, 0 };
        for (0..NZ) |k| {
            const zk: i32 = @intCast(zc & 3);
            zc >>= 2;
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
    const N = 22;
    var m = ex.Model.init(g);
    errdefer m.deinit();
    var profits: [N]i32 = undefined;
    var w1: [N]i32 = undefined;
    var w2: [N]i32 = undefined;
    for (0..N) |i| {
        w1[i] = @intCast(8 + ((i * 5 + 2) % 11));
        w2[i] = @intCast(7 + ((i * 3 + 4) % 10));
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
        };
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

const RunStats = struct {
    p50_ms: f64,
    min_ms: f64,
    max_ms: f64,
    nodes: usize,
    cuts: usize,
    ct_rows: usize,
    ct_coeffs: usize,
    heur_adm: usize,
    rc_fixed: usize,
    mir_adm: usize,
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
        .ct_rows = 0,
        .ct_coeffs = 0,
        .heur_adm = 0,
        .rc_fixed = 0,
        .mir_adm = 0,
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
        last.ct_rows = s.exact_coeff_tighten_stats.rows_tightened;
        last.ct_coeffs = s.exact_coeff_tighten_stats.coefficients_tightened;
        last.heur_adm = s.exact_heuristic_stats.admitted;
        last.rc_fixed = s.exact_rc_fix_stats.fixed_variables;
        last.mir_adm = s.exact_mir_stats.admitted;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    last.p50_ms = samples[n / 2];
    last.min_ms = samples[0];
    last.max_ms = samples[n - 1];
    return last;
}

fn printRow(out: *std.Io.Writer, name: []const u8, r: RunStats) !void {
    try out.print(
        "{s:<36} p50={d:.3}ms ({d:.3}..{d:.3}) nodes={d} ct={d}/{d} heur={d} rc={d} mir={d}\n",
        .{ name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.ct_rows, r.ct_coeffs, r.heur_adm, r.rc_fixed, r.mir_adm },
    );
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.8 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});
    try out.flush();

    // 1. Loose Big-M Fixed-Charge Facility Network (BigMFac14)
    {
        var inst = try buildBigMFacility14(g);
        defer inst.model.deinit();
        try printRow(out, "BigMFac14 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "BigMFac14 exact_coeff_tighten", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true }, inst.oracle_obj, 5));
        try printRow(out, "BigMFac14 ct + heur", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true }, inst.oracle_obj, 5));
        try printRow(out, "BigMFac14 ct + heur + rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_rc_fix = true }, inst.oracle_obj, 5));
    }

    // 2. Loose Big-M Capacitated Lot-Sizing (BigMLot14: q_t <= total_demand * y_t)
    {
        var inst = try buildLotSizing(g, 14, true);
        defer inst.model.deinit();
        try printRow(out, "BigMLot14 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "BigMLot14 exact_coeff_tighten", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true }, inst.oracle_obj, 5));
        try printRow(out, "BigMLot14 ct + heur", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true }, inst.oracle_obj, 5));
        try printRow(out, "BigMLot14 ct+heur+mir(d2)+rc+rel", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_mir = true, .exact_mir_node_max_depth = 2, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 3. Standard v0.1.7 Capacitated Lot-Sizing (LotSize16: coeff tightening + root-incumbent-unlocked rc_fix!)
    {
        var inst = try buildLotSizing(g, 16, false);
        defer inst.model.deinit();
        try printRow(out, "LotSize16 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 exact_primal_heuristic", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0 }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 exact_coeff_tighten", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 ct + heur", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0 }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 mir(d2)+rc+rel (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_mir = true, .exact_mir_node_max_depth = 2, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 heur+mir(d2)+rc+rel", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_mir = true, .exact_mir_node_max_depth = 2, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
        try printRow(out, "LotSize16 ct+heur+rc+rel", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2 }, inst.oracle_obj, 5));
    }

    // 4. Generalized Assignment (GAP3x10)
    {
        var inst = try buildGap3x10(g);
        defer inst.model.deinit();
        try printRow(out, "GAP3x10 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 exact_rc_fix (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_rc_fix = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 exact_primal_heuristic", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true }, inst.oracle_obj, 5));
        try printRow(out, "GAP3x10 heur + exact_rc_fix", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true, .exact_rc_fix = true }, inst.oracle_obj, 5));
    }

    // 5. Continuous-Start Loose 4*H Big-M Scheduling (ContDag16) & Standard DagSched16
    {
        var inst = try buildDagScheduling(g, 16, true);
        defer inst.model.deinit();
        try printRow(out, "ContDag16 default (4*H big-M)", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "ContDag16 exact_coeff_tighten", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000, .exact_coeff_tighten = true }, inst.oracle_obj, 5));
        try printRow(out, "ContDag16 pre+ct+mir+rel", try medianMs(io, &inst.model, .{ .exact_presolve = true, .exact_coeff_tighten = true, .exact_mir = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
    }
    {
        var inst = try buildDagScheduling(g, 16, false);
        defer inst.model.deinit();
        try printRow(out, "DagSched16 default (v0.1.7)", try medianMs(io, &inst.model, .{ .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 pre+mir+rc+rel (v0.1.7)", try medianMs(io, &inst.model, .{ .exact_presolve = true, .exact_mir = true, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 pre+ct+mir+rc+rel", try medianMs(io, &inst.model, .{ .exact_presolve = true, .exact_coeff_tighten = true, .exact_mir = true, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "DagSched16 pre+ct+heur+mir+rc+rel", try medianMs(io, &inst.model, .{ .exact_presolve = true, .exact_coeff_tighten = true, .exact_primal_heuristic = true, .exact_heuristic_max_depth = 0, .exact_mir = true, .exact_rc_fix = true, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .max_nodes = 50000 }, inst.oracle_obj, 5));
    }

    // 6. RcPack22, CapExp14, K8 (honest disclosure of neutral/slower small-tree cases + wins)
    {
        var inst = try buildRcPack22(g);
        defer inst.model.deinit();
        try printRow(out, "RcPack22 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "RcPack22 heur+rc+cover+mir", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true, .exact_rc_fix = true, .exact_cover = true, .exact_mir = true }, inst.oracle_obj, 5));
    }
    {
        var inst = try buildCapExpansion14(g);
        defer inst.model.deinit();
        try printRow(out, "CapExp14 default (v0.1.7)", try medianMs(io, &inst.model, .{ .max_nodes = 50000 }, inst.oracle_obj, 5));
        try printRow(out, "CapExp14 heur + rc_fix + mir", try medianMs(io, &inst.model, .{ .max_nodes = 50000, .exact_primal_heuristic = true, .exact_rc_fix = true, .exact_mir = true }, inst.oracle_obj, 5));
    }
    {
        var m = try k8(g);
        defer m.deinit();
        try printRow(out, "K8 default (v0.1.7)", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000 }, 7.5, 5));
        try printRow(out, "K8 exact_coeff_tighten", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_coeff_tighten = true }, 7.5, 5));
        try printRow(out, "K8 exact_primal_heuristic", try medianMs(io, &m, .{ .strong_candidates = 2, .max_nodes = 20000, .exact_primal_heuristic = true }, 7.5, 5));
    }
}
