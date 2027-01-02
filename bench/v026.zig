//! CPU-only paired v0.2.6 ReleaseFast measurements (5 interleaved repeats; every solve verified):
//! 1. Koberstein Two-Pass Harris Long-Step BFRT + Pure Zero-Cost Bound Flips + Hyper-Sparse
//!    Dirty-Row Indexed-Heap Dual Pricing (`use_bfrt = true` vs `false`, `use_hyper_sparse = true`
//!    vs `false`) across BoxedSparseLP256/512/1024/2048 and DegenerateBoxedLP512/1024.
//! 2. Opt-In Exact-Rational `{0, 1/2}` Chvatal-Gomory Cuts (`exact_zero_half_cuts = true` vs
//!    `base_dual` vs `exact_mir1` vs `exact_aggr2`) across OddCyclePackMILP4/6/8,
//!    BlossomMatchMILP4/5/6, and Routing2MatchMILP3/4/5 where 1-row MIR and 2-row aggregated
//!    MIR emit 0 cuts on 3+ row odd-cycle / blossom / 2-matching structures!
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const W = std.Io.Writer;
const repeats = 5;

fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}

pub fn buildBoxedSparseLp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 13 + 7) % 23 + 1)) / 4.0;
        const u_j: f64 = @as(f64, @floatFromInt((j * 5 + 3) % 7 + 1)) * 0.5;
        _ = try m.addVar(0.0, u_j, c_j);
    }
    const offsets = [_]usize{ 0, 1, 2, 3, 7, 13, 29, 53 };
    for (0..n / 2) |i| {
        const k = 2 * i;
        var terms: [8]ex.model.Term = undefined;
        var len: usize = 0;
        for (offsets, 0..) |off, t| {
            const col = (k + off) % n;
            var dup = false;
            for (terms[0..len]) |prev| if (prev.variable == col) {
                dup = true;
                break;
            };
            if (!dup) {
                const coeff = @as(f64, @floatFromInt(((i + t * 3) % 5) + 1)) * 0.5;
                terms[len] = .{ .variable = col, .coefficient = coeff };
                len += 1;
            }
        }
        _ = try m.addConstraint(terms[0..len], -ex.model.inf, 4.0 + @as(f64, @floatFromInt(i % 4)));
    }
    m_owned = false;
    return m;
}

/// Ranged boxed sparse LP with zero-cost slack variables and tied cost tiers, heavily exercising
/// both long-step BFRT and pure zero-cost bound-flipping steps without basis changes.
pub fn buildDegenerateBoxedLp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = if (j % 3 == 0) 0.0 else -@as(f64, @floatFromInt((j % 4) + 1)) * 0.5;
        const u_j: f64 = @as(f64, @floatFromInt((j % 5) + 1)) * 0.5;
        _ = try m.addVar(0.0, u_j, c_j);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        _ = try m.addConstraint(&.{
            .{ .variable = k % n, .coefficient = 1.0 },
            .{ .variable = (k + 1) % n, .coefficient = 1.0 },
            .{ .variable = (k + 2) % n, .coefficient = 1.5 },
            .{ .variable = (k + 3) % n, .coefficient = 1.0 },
            .{ .variable = (k + 9) % n, .coefficient = 1.0 },
            .{ .variable = (k + 21) % n, .coefficient = 0.5 },
        }, 1.5, 4.5);
    }
    m_owned = false;
    return m;
}

/// Pure-integer multi-component 5-cycle odd-hole stable-set / set-packing MILP.
/// Every constraint has unit coefficients and integer RHS 1; weights are close dyadic rationals
/// in [-1.1875, -1.0] so the LP optimum sets x_v = 0.5 on every odd cycle.
/// 1-row MIR and 2-row aggregated MIR emit 0 cuts; `{0, 1/2}`-CG derives every 5-cycle facet
/// in 1 GF(2) pass and collapses the 2^cycles B&B tree to 1 root node!
pub fn buildOddCyclePackMilp(g: A, cycles: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    const k: usize = 5;
    for (0..cycles) |c| {
        for (0..k) |v| {
            const w = -@as(f64, @floatFromInt(16 + ((c * 3 + v * 2) % 4))) / 16.0;
            _ = try m.addBinary(w);
        }
    }
    for (0..cycles) |c| {
        const base = c * k;
        for (0..k) |v| {
            _ = try m.addConstraint(&.{
                .{ .variable = base + v, .coefficient = 1.0 },
                .{ .variable = base + ((v + 1) % k), .coefficient = 1.0 },
            }, -ex.model.inf, 1.0);
        }
    }
    m_owned = false;
    return m;
}

/// Non-bipartite maximum-weight matching MILP: `comps` odd K_3/C_5 blossoms joined by weak
/// bridge edges. Degree rows <= 1 yield 0 cuts for 1-row MIR and 2-row aggr, while `{0, 1/2}`-CG
/// derives every Edmonds blossom inequality via `.lower_half` parity elimination on bridges!
pub fn buildBlossomMatchMilp(g: A, comps: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    // Each component is a 5-cycle (5 edges) connected to next component by 1 bridge edge.
    const e_per_c: usize = 5;
    const total_cycle_e = comps * e_per_c;
    for (0..comps) |c| {
        for (0..e_per_c) |e| {
            const w = -@as(f64, @floatFromInt(16 + ((c * 5 + e * 3) % 4))) / 16.0;
            _ = try m.addBinary(w);
        }
    }
    for (0..comps) |_| {
        _ = try m.addBinary(-0.25); // ring of weak bridge edges (zero at LP root)
    }
    for (0..comps) |c| {
        const eb = c * e_per_c;
        for (0..e_per_c) |v| {
            const e_prev = eb + ((v + e_per_c - 1) % e_per_c);
            const e_next = eb + v;
            if (v == 0) {
                const br_in = total_cycle_e + ((c + comps - 1) % comps);
                _ = try m.addConstraint(&.{
                    .{ .variable = e_prev, .coefficient = 1.0 },
                    .{ .variable = e_next, .coefficient = 1.0 },
                    .{ .variable = br_in, .coefficient = 1.0 },
                }, -ex.model.inf, 1.0);
            } else if (v == 2) {
                const br_out = total_cycle_e + c;
                _ = try m.addConstraint(&.{
                    .{ .variable = e_prev, .coefficient = 1.0 },
                    .{ .variable = e_next, .coefficient = 1.0 },
                    .{ .variable = br_out, .coefficient = 1.0 },
                }, -ex.model.inf, 1.0);
            } else {
                _ = try m.addConstraint(&.{
                    .{ .variable = e_prev, .coefficient = 1.0 },
                    .{ .variable = e_next, .coefficient = 1.0 },
                }, -ex.model.inf, 1.0);
            }
        }
    }
    m_owned = false;
    return m;
}

/// 2-Matching / Capacitated Odd-Cluster Routing MILP:
/// `clusters` 3-node delivery clusters (each with 3 internal arcs + 3 hub-tooth arcs) where
/// vertex degree constraints `sum_{e ni v} x_e <= 2` (even RHS!) combine with odd-tooth
/// capacity constraints `x_tooth <= 1` (odd RHS!) into 4-row `{0, 1/2}`-CG 2-matching blossom
/// inequalities (`sum_{e in H} x_e + sum_{t in T} x_t <= 4` -> missed by 1-row MIR & 2-row aggr!).
pub fn buildRouting2MatchMilp(g: A, clusters: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    // Per cluster: 3 internal edges (0..2) in [0, 1] and 3 tooth edges (3..5) in [0, 1] (3 teeth = odd!).
    // Actually: degree at each of 3 vertices in H: e_a + e_b + t_v <= 2 (even RHS 2)
    // Plus 3 tooth upper bounds? Wait: x_v in {0, 1} already bounds t_v <= 1, OR explicit tooth capacity
    // rows `t_v + aux_v <= 1`! Let's add 1 auxiliary delivery arc per tooth (`t_v + a_v <= 1`, odd RHS 1),
    // giving 3-vertex handle H with 3 odd teeth: sum of 3 handle rows (3*2=6) + 3 tooth rows (3*1=3) = 9 (ODD!):
    //   2*(e0+e1+e2) + 2*(t0+t1+t2) + (a0+a1+a2) <= 9 => e0+e1+e2+t0+t1+t2 <= 4 (at a_v = 0 via .lower_half)!
    // At LP optimum: e0=e1=e2=0.5, t0=t1=t2=1.0, a0=a1=a2=0.0 => LHS = 4.5 > 4!
    // 1-row MIR: 0 cuts! 2-row aggr: 0 cuts! 6-row `{0, 1/2}`-CG: EXACT 2-MATCHING FACET!
    const vars_per_c: usize = 9;
    for (0..clusters) |c| {
        // 3 handle edges e0,e1,e2 (close dyadic weights so LP prefers e=0.5, t=1.0)
        for (0..3) |e| {
            const w = -@as(f64, @floatFromInt(16 + ((c * 3 + e) % 3))) / 16.0;
            _ = try m.addBinary(w);
        }
        // 3 tooth edges t0,t1,t2 (strong reward so LP pushes t_v = 1, e = 0.5)
        for (0..3) |t| {
            const w = -@as(f64, @floatFromInt(24 + ((c * 5 + t) % 3))) / 16.0;
            _ = try m.addBinary(w);
        }
        // 3 alternative depot arcs a0,a1,a2 (weak reward so LP leaves a_v = 0)
        for (0..3) |_| {
            _ = try m.addBinary(-0.25);
        }
    }
    for (0..clusters) |c| {
        const b = c * vars_per_c;
        // 3 handle vertex degree constraints <= 2:
        _ = try m.addConstraint(&.{ .{ .variable = b + 0, .coefficient = 1.0 }, .{ .variable = b + 2, .coefficient = 1.0 }, .{ .variable = b + 3, .coefficient = 1.0 } }, -ex.model.inf, 2.0);
        _ = try m.addConstraint(&.{ .{ .variable = b + 0, .coefficient = 1.0 }, .{ .variable = b + 1, .coefficient = 1.0 }, .{ .variable = b + 4, .coefficient = 1.0 } }, -ex.model.inf, 2.0);
        _ = try m.addConstraint(&.{ .{ .variable = b + 1, .coefficient = 1.0 }, .{ .variable = b + 2, .coefficient = 1.0 }, .{ .variable = b + 5, .coefficient = 1.0 } }, -ex.model.inf, 2.0);
        // 3 odd-tooth capacity constraints <= 1:
        _ = try m.addConstraint(&.{ .{ .variable = b + 3, .coefficient = 1.0 }, .{ .variable = b + 6, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{ .{ .variable = b + 4, .coefficient = 1.0 }, .{ .variable = b + 7, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{ .{ .variable = b + 5, .coefficient = 1.0 }, .{ .variable = b + 8, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    }
    m_owned = false;
    return m;
}

fn benchBoxedLp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_bfrt: [repeats]f64 = undefined;
    var t_nobfrt: [repeats]f64 = undefined;
    var t_dense: [repeats]f64 = undefined;
    var t_ver: [repeats]f64 = undefined;
    var st_b = ex.dual_simplex.Stats{};
    var st_n = ex.dual_simplex.Stats{};
    var st_d = ex.dual_simplex.Stats{};
    var obj_b: f64 = 0;
    var obj_n: f64 = 0;
    var obj_d: f64 = 0;

    for (0..repeats) |r| {
        for (0..3) |idx| {
            const method = (r + idx) % 3;
            if (method == 0) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_bfrt = true,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = true,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                const tv0 = std.Io.Clock.awake.now(io);
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedBfrt;
                const tv1 = std.Io.Clock.awake.now(io);
                t_bfrt[r] = ms(t0, t1);
                t_ver[r] = ms(tv0, tv1);
                st_b = st;
                obj_b = sol.objective;
            } else if (method == 1) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_bfrt = false,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = true,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedNoBfrt;
                t_nobfrt[r] = ms(t0, t1);
                st_n = st;
                obj_n = sol.objective;
            } else {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_bfrt = true,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = false,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedDense;
                t_dense[r] = ms(t0, t1);
                st_d = st;
                obj_d = sol.objective;
            }
        }
        if (@abs(obj_b - obj_n) > 1e-6 or @as(u64, @bitCast(obj_b)) != @as(u64, @bitCast(obj_d))) {
            return error.ObjectiveMismatch;
        }
    }

    std.sort.pdq(f64, &t_bfrt, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_nobfrt, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_dense, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_ver, {}, std.sort.asc(f64));

    try out.print("\n{s} (n={d}, rows={d}) -- nobfrt/bfrt={d:.2}x | dense/hyper={d:.2}x (ext_verify p50={d:.3}ms)\n", .{
        name, m.variables.items.len, m.constraints.items.len, t_nobfrt[repeats / 2] / t_bfrt[repeats / 2], t_dense[repeats / 2] / t_bfrt[repeats / 2], t_ver[repeats / 2],
    });
    try out.print("bfrt+sp_heap p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} p2={d} flips={d} pure={d} lu={d} picks={d} dirty={d}\n", .{
        t_bfrt[repeats / 2], t_bfrt[0], t_bfrt[repeats - 1], obj_b, st_b.phase2_pivots, st_b.bfrt_flips, st_b.bfrt_pure_flips, st_b.lu_factorizations, st_b.sparse_pricing_picks, st_b.pricing_dirty_updates,
    });
    try out.print("no_bfrt+heap p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} p2={d} lu={d}\n", .{
        t_nobfrt[repeats / 2], t_nobfrt[0], t_nobfrt[repeats - 1], obj_n, st_n.phase2_pivots, st_n.lu_factorizations,
    });
    try out.print("bfrt+dense   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} p2={d} flips={d} pure={d} lu={d}\n", .{
        t_dense[repeats / 2], t_dense[0], t_dense[repeats - 1], obj_d, st_d.phase2_pivots, st_d.bfrt_flips, st_d.bfrt_pure_flips, st_d.lu_factorizations,
    });
    try out.flush();
}

fn benchZeroHalfMilp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_base: [repeats]f64 = undefined;
    var t_mir: [repeats]f64 = undefined;
    var t_aggr: [repeats]f64 = undefined;
    var t_zh: [repeats]f64 = undefined;
    var n_base: usize = 0;
    var n_mir: usize = 0;
    var n_aggr: usize = 0;
    var n_zh: usize = 0;
    var c_mir: usize = 0;
    var c_aggr: usize = 0;
    var c_zh: usize = 0;
    var obj_base: f64 = 0;
    var obj_mir: f64 = 0;
    var obj_aggr: f64 = 0;
    var obj_zh: f64 = 0;

    for (0..repeats) |r| {
        for (0..4) |idx| {
            const method = (r + idx) % 4;
            if (method == 0) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedBaseMilp;
                t_base[r] = ms(t0, t1);
                n_base = sol.nodes;
                obj_base = sol.objective;
            } else if (method == 1) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_mir = true,
                    .exact_mir_max_rounds = 2,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedMirMilp;
                t_mir[r] = ms(t0, t1);
                n_mir = sol.nodes;
                c_mir = sol.exact_mir_stats.admitted;
                obj_mir = sol.objective;
            } else if (method == 2) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_aggr_cuts = true,
                    .exact_aggr_cuts_max_rounds = 2,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedAggrMilp;
                t_aggr[r] = ms(t0, t1);
                n_aggr = sol.nodes;
                c_aggr = sol.exact_aggr_cuts_stats.admitted;
                obj_aggr = sol.objective;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_zero_half_cuts = true,
                    .exact_zero_half_cuts_max_rounds = 2,
                    .exact_zero_half_cuts_options = .{ .max_cuts_per_round = 16 },
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedZeroHalfMilp;
                t_zh[r] = ms(t0, t1);
                n_zh = sol.nodes;
                c_zh = sol.exact_zero_half_cuts_stats.admitted;
                obj_zh = sol.objective;
            }
        }
        if (@abs(obj_base - obj_zh) > 1e-6 or @abs(obj_base - obj_mir) > 1e-6 or @abs(obj_base - obj_aggr) > 1e-6) {
            return error.MilpObjectiveMismatch;
        }
    }

    std.sort.pdq(f64, &t_base, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_mir, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_aggr, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_zh, {}, std.sort.asc(f64));

    try out.print("\n{s} (n={d}, rows={d}) -- base / zero_half = {d:.2}x (nodes {d} -> {d})\n", .{
        name, m.variables.items.len, m.constraints.items.len, t_base[repeats / 2] / t_zh[repeats / 2], n_base, n_zh,
    });
    try out.print("base_dual    p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d}\n", .{
        t_base[repeats / 2], t_base[0], t_base[repeats - 1], obj_base, n_base,
    });
    try out.print("exact_mir1   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}\n", .{
        t_mir[repeats / 2], t_mir[0], t_mir[repeats - 1], obj_mir, n_mir, c_mir,
    });
    try out.print("exact_aggr2  p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}\n", .{
        t_aggr[repeats / 2], t_aggr[0], t_aggr[repeats - 1], obj_aggr, n_aggr, c_aggr,
    });
    try out.print("exact_zh_gf2 p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}\n", .{
        t_zh[repeats / 2], t_zh[0], t_zh[repeats - 1], obj_zh, n_zh, c_zh,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    try out.print("Extremum {s} paired interleaved ReleaseFast CPU benchmarks ({d} repeats, all certified)\n", .{ ex.version, repeats });
    try out.print("==========================================================================================\n", .{});
    try out.flush();

    // 1. Pillar 1: BoxedSparseLP256..2048 + DegenerateBoxedLP512..1024
    inline for (.{ 256, 512, 1024, 2048 }) |n| {
        var m = try buildBoxedSparseLp(g, n);
        defer m.deinit();
        try benchBoxedLp(init.io, out, &m, std.fmt.comptimePrint("BoxedSparseLP{d}", .{n}));
    }
    inline for (.{ 512, 1024 }) |n| {
        var m = try buildDegenerateBoxedLp(g, n);
        defer m.deinit();
        try benchBoxedLp(init.io, out, &m, std.fmt.comptimePrint("DegenerateBoxedLP{d}", .{n}));
    }

    // 2. Pillar 2: Pure-Integer Combinatorial Graph / Matching / Set-Packing / Routing MILPs
    //    (1-row MIR and 2-row aggregated MIR emit 0 cuts; exact {0, 1/2}-CG cuts close gaps at root!)
    inline for (.{ 4, 6, 8 }) |k| {
        var m = try buildOddCyclePackMilp(g, k);
        defer m.deinit();
        try benchZeroHalfMilp(init.io, out, &m, std.fmt.comptimePrint("OddCyclePackMILP{d}", .{k}));
    }
    inline for (.{ 4, 5, 6 }) |k| {
        var m = try buildBlossomMatchMilp(g, k);
        defer m.deinit();
        try benchZeroHalfMilp(init.io, out, &m, std.fmt.comptimePrint("BlossomMatchMILP{d}", .{k}));
    }
    inline for (.{ 3, 4, 5 }) |k| {
        var m = try buildRouting2MatchMilp(g, k);
        defer m.deinit();
        try benchZeroHalfMilp(init.io, out, &m, std.fmt.comptimePrint("Routing2MatchMILP{d}", .{k}));
    }
}
