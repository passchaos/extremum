//! Deterministic branch-and-bound with warm dual reoptimization, strong branching,
//! pseudocosts, rounding, diving, L1 feasibility pump, GMI, MIR, and cover cuts.
//! Parallelism evaluates sibling relaxations; queue decisions remain serial.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const cut_math = @import("milp_cuts.zig");
const exact_coeff_tighten = @import("exact_coeff_tighten.zig");
const exact_conflict = @import("exact_conflict.zig");
const exact_implied_bounds = @import("exact_implied_bounds.zig");
const exact_cover = @import("exact_cover.zig");
const exact_heuristic = @import("exact_heuristic.zig");
const exact_lns = @import("exact_lns.zig");
const exact_mir = @import("exact_mir.zig");
const exact_aggr_cuts = @import("exact_aggr_cuts.zig");
const exact_zero_half = @import("exact_zero_half.zig");
const clock_guard = @import("clock_guard.zig");
const ObserverLatch = clock_guard.ObserverLatch;
const GuardedClock = clock_guard.GuardedClock;
const exact_rc_fix = @import("exact_rc_fix.zig");
const exact_gmi = @import("exact_gmi.zig");
const rational_dual = @import("rational_dual.zig");
const rational_presolve = @import("rational_presolve.zig");
const exact_presolve = @import("exact_presolve.zig");
const crossover = @import("crossover.zig");
const dual_simplex = @import("dual_simplex.zig");
const Allocator = std.mem.Allocator;
pub const BranchingRule = enum { most_fractional, pseudocost, reliability };
pub const Options = struct {
    max_nodes: usize = 100000,
    tolerance: f64 = 1e-7,
    threads: usize = 1,
    strong_candidates: usize = 3,
    reliability: usize = 2,
    branching: BranchingRule = .most_fractional,
    diving: bool = false,
    cuts: bool = true,
    cut_rounds: usize = 2,
    pump_iterations: usize = 4,
    exact_presolve: bool = false,
    exact_probe: bool = false,
    exact_presolve_options: rational_presolve.Options = .{},
    exact_coeff_tighten: bool = false,
    exact_coeff_tighten_options: exact_coeff_tighten.Options = .{},
    exact_conflict_clique: bool = false,
    exact_conflict_max_rounds: usize = 2,
    exact_conflict_options: exact_conflict.Options = .{},
    exact_implied_bounds: bool = false,
    exact_implied_bounds_max_rounds: usize = 2,
    exact_implied_bounds_options: exact_implied_bounds.Options = .{},
    exact_primal_heuristic: bool = false,
    exact_heuristic_max_depth: usize = 1,
    exact_heuristic_options: exact_heuristic.Options = .{},
    exact_rins_dins: bool = false,
    exact_rins_dins_max_depth: usize = 4,
    exact_rins_dins_frequency: usize = 8,
    exact_lns_options: exact_lns.Options = .{},
    exact_cover: bool = false,
    exact_cover_max_rounds: usize = 2,
    exact_cover_options: exact_cover.Options = .{},
    exact_mir: bool = false,
    exact_mir_max_rounds: usize = 2,
    exact_mir_node_max_depth: usize = 0,
    exact_mir_node_max_rounds: usize = 1,
    exact_mir_options: exact_mir.Options = .{},
    /// Opt-in exact-rational 2-row aggregated MIR/c-MIR cuts verified on the original
    /// unrelaxed MILP (default false, leaving v0.2.4 defaults 100% bit-compatible).
    exact_aggr_cuts: bool = false,
    exact_aggr_cuts_max_rounds: usize = 2,
    exact_aggr_cuts_node_max_depth: usize = 0,
    exact_aggr_cuts_node_max_rounds: usize = 1,
    exact_aggr_cuts_options: exact_aggr_cuts.Options = .{},
    /// Opt-in exact-rational `{0, 1/2}` Chvatal-Gomory cuts via GF(2) elimination
    /// verified on the original unrelaxed MILP (default false, leaving v0.2.5 defaults bit-compatible).
    exact_zero_half_cuts: bool = false,
    exact_zero_half_cuts_max_rounds: usize = 2,
    exact_zero_half_cuts_node_max_depth: usize = 0,
    exact_zero_half_cuts_node_max_rounds: usize = 1,
    exact_zero_half_cuts_options: exact_zero_half.Options = .{},
    exact_rc_fix: bool = false,
    exact_rc_fix_max_depth: usize = 4,
    exact_rc_fix_options: exact_rc_fix.Options = .{},
    exact_gmi: bool = false,
    exact_gmi_max_rounds: usize = 1,
    exact_gmi_node_max_depth: usize = 0,
    exact_gmi_node_max_rounds: usize = 1,
    exact_gmi_options: exact_gmi.Options = .{},
    exact_dual_bound: bool = false,
    exact_dual_options: rational_dual.Options = .{},
    /// Opt-in sparse dual simplex warm-start re-optimization for B&B child subproblems
    /// and post-cut relaxations (default false; preserves 100% legacy behavior when off).
    use_sparse_dual_reopt: bool = false,
    /// Opt-in interior-point barrier + certified crossover root LP engine (default false).
    use_barrier_crossover_root: bool = false,
    /// Opt-in certified exact-rational structural MILP presolve (singleton/doubleton/forcing/
    /// parallel/dual/dominated/implied-free reductions + zero-tolerance original postsolve;
    /// default false, keeping v0.2.3 defaults 100% unchanged).
    exact_structural_presolve: bool = false,
    exact_structural_presolve_options: exact_presolve.Options = .{},
};
pub const Status = enum { optimal, infeasible, unbounded, node_limit };
pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    x: []f64,
    objective: f64,
    best_bound: f64,
    nodes: usize,
    cuts: usize,
    exact_presolve_stats: rational_presolve.Stats = .{},
    exact_coeff_tighten_stats: exact_coeff_tighten.Stats = .{},
    exact_conflict_stats: exact_conflict.Stats = .{},
    exact_implied_bounds_stats: exact_implied_bounds.Stats = .{},
    exact_heuristic_stats: exact_heuristic.Stats = .{},
    exact_lns_stats: exact_lns.Stats = .{},
    exact_cover_stats: exact_cover.Stats = .{},
    exact_mir_stats: exact_mir.Stats = .{},
    exact_aggr_cuts_stats: exact_aggr_cuts.Stats = .{},
    exact_zero_half_cuts_stats: exact_zero_half.Stats = .{},
    exact_rc_fix_stats: exact_rc_fix.Stats = .{},
    exact_gmi_stats: exact_gmi.Stats = .{},
    exact_dual_stats: rational_dual.Stats = .{},
    dual_reopt_stats: dual_simplex.Stats = .{},
    barrier_root_stats: crossover.Stats = .{},
    exact_structural_presolve_stats: exact_presolve.Stats = .{},
    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.* = undefined;
    }
};
/// Integer membership is exact; tolerance applies only to requested numerical
/// row/bound checks. Incumbents and unbounded bases use tolerance zero.
pub fn feasible(m: *const model.Model, x: []const f64, tol: f64, integer: bool) bool {
    if (x.len != m.variables.items.len or !std.math.isFinite(tol) or tol < 0 or m.quadratic.items.len != 0 or m.cones.items.len != 0) return false;
    for (x, m.variables.items) |v, b| {
        if (!std.math.isFinite(v)) return false;
        if (integer and b.kind != .continuous and v != @round(v)) return false;
        if (integer and b.kind == .binary and v != 0 and v != 1) return false;
        var sum = cert.Sum{};
        sum.add(v, 1);
        if (std.math.isFinite(b.upper) and !sum.le(b.upper, tol)) return false;
        sum = .{};
        sum.add(-v, 1);
        if (std.math.isFinite(b.lower) and !sum.le(-b.lower, tol)) return false;
    }
    for (m.constraints.items) |r| {
        var sum = cert.Sum{};
        for (r.terms) |t| {
            if (t.variable >= x.len) return false;
            sum.add(t.coefficient, x[t.variable]);
        }
        if (!sum.valid) return false;
        if (std.math.isFinite(r.upper) and !sum.le(r.upper, tol)) return false;
        sum.negative = !sum.negative;
        if (std.math.isFinite(r.lower) and !sum.le(-r.lower, tol)) return false;
    }
    return true;
}
/// An incumbent's reported value is an outward upper bound on its exact cost.
fn objective(m: *const model.Model, x: []const f64) ?f64 {
    var sum = cert.Sum{};
    sum.add(m.objective_offset, 1);
    for (x, m.variables.items) |a, b| sum.add(a, b.cost);
    return cut_math.roundUpper(sum);
}
fn relaxationOptions(m: *const model.Model, algorithm: simplex.Algorithm) simplex.Options {
    var tolerance: f64 = 1e-9;
    for (m.variables.items) |v| if (v.cost != 0) {
        tolerance = @min(tolerance, @abs(v.cost) * 0x1p-10);
    };
    for (m.constraints.items) |r| for (r.terms) |t| if (t.coefficient != 0) {
        tolerance = @min(tolerance, @abs(t.coefficient) * 0x1p-10);
    };
    return .{ .algorithm = algorithm, .tolerance = @max(tolerance, std.math.nextAfter(f64, 0, 1)) };
}
/// Sparse factorization may reject a small but nonzero pivot, or an inherited
/// warm tableau may accumulate drift across deep B&B updates. Re-solving cold via
/// the independently certificate-verified dictionary path never waives verification.
fn solveRelaxation(m: *const model.Model, options: simplex.Options, basis: ?*const simplex.Basis) !model.LpSolution {
    return solveRelaxationEx(m, options, basis, false);
}
fn solveRelaxationEx(m: *const model.Model, options: simplex.Options, basis: ?*const simplex.Basis, warm_drift_retry: bool) !model.LpSolution {
    return m.solveLpWarm(options, basis) catch |err| {
        if (err != error.Singular and !(warm_drift_retry and basis != null and err == error.UncertifiedSolution)) return err;
        var fallback = options;
        fallback.algorithm = .dictionary;
        return m.solveLp(fallback);
    };
}
const RelaxResult = struct {
    lp: model.LpSolution,
    dual_basis: ?dual_simplex.BoundedBasis = null,
    fn deinit(r: *RelaxResult) void {
        r.lp.deinit();
        if (r.dual_basis) |*db| db.deinit();
    }
};
fn solveRootRelaxation(
    m: *const model.Model,
    lp_options: simplex.Options,
    o: Options,
    barrier_root_stats: *crossover.Stats,
    dual_reopt_stats: *dual_simplex.Stats,
) !RelaxResult {
    const g = m.allocator;
    if (o.use_barrier_crossover_root) {
        const cx_tol = @max(lp_options.tolerance, 1e-8);
        if (crossover.solveLpWithCrossover(
            g,
            m,
            .{ .tolerance = cx_tol, .kkt_solver = .sparse_ldl, .hsd = .auto },
            .{ .tolerance = cx_tol },
            null,
            barrier_root_stats,
        )) |cx_val| {
            var cx = cx_val;
            var cx_alive = true;
            errdefer if (cx_alive) cx.deinit();
            if (cx.status == .optimal or cx.status == .infeasible or cx.status == .unbounded) {
                var db: ?dual_simplex.BoundedBasis = null;
                errdefer if (db) |*b| b.deinit();
                if (cx.status == .optimal and o.use_sparse_dual_reopt) {
                    db = dual_simplex.boundedBasisFromCrossover(g, &cx) catch |err| blk: {
                        if (err == error.OutOfMemory) return err;
                        break :blk null;
                    };
                }
                const lp = cx.lp;
                if (cx.basis_certificate) |*bc| bc.deinit();
                cx_alive = false;
                return .{ .lp = lp, .dual_basis = db };
            }
            cx.deinit();
            cx_alive = false;
        } else |err| {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
        }
        return .{ .lp = try solveRelaxation(m, lp_options, null), .dual_basis = null };
    }
    if (o.use_sparse_dual_reopt) {
        const ds_tol = @min(1e-8, @max(lp_options.tolerance, 1e-11));
        if (dual_simplex.solveLp(g, m, .{ .tolerance = ds_tol, .dual_tolerance = ds_tol }, dual_reopt_stats)) |ds_val| {
            var ds = ds_val;
            if (ds.status == .optimal or ds.status == .infeasible or ds.status == .unbounded) {
                const lp = ds.lp;
                const db = ds.bounded_basis;
                if (ds.basis_certificate) |*bc| bc.deinit();
                return .{ .lp = lp, .dual_basis = db };
            }
            ds.deinit();
        } else |err| {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
        }
        return .{ .lp = try solveRelaxation(m, lp_options, null), .dual_basis = null };
    }
    return .{ .lp = try solveRelaxation(m, lp_options, null), .dual_basis = null };
}
fn solveNodeRelaxation(
    m: *const model.Model,
    lp_options: simplex.Options,
    parent_basis: ?*const simplex.Basis,
    parent_dual_basis: ?*const dual_simplex.BoundedBasis,
    use_sparse_dual: bool,
    warm_drift_retry: bool,
    dual_reopt_stats: *dual_simplex.Stats,
) !RelaxResult {
    if (use_sparse_dual) {
        const g = m.allocator;
        const ds_tol = @min(1e-8, @max(lp_options.tolerance, 1e-11));
        const ds_opts = dual_simplex.Options{ .tolerance = ds_tol, .dual_tolerance = ds_tol };
        const res = if (parent_dual_basis) |pdb|
            dual_simplex.reoptimizeFromBasis(g, m, .{ .bounded_basis = pdb }, ds_opts, dual_reopt_stats)
        else
            dual_simplex.solveLp(g, m, ds_opts, dual_reopt_stats);
        if (res) |ds_val| {
            var ds = ds_val;
            if (ds.status == .optimal or ds.status == .infeasible or ds.status == .unbounded) {
                const lp = ds.lp;
                const db = ds.bounded_basis;
                if (ds.basis_certificate) |*bc| bc.deinit();
                return .{ .lp = lp, .dual_basis = db };
            }
            ds.deinit();
        } else |err| {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
        }
        return .{ .lp = try solveRelaxationEx(m, lp_options, parent_basis, true), .dual_basis = null };
    }
    return .{ .lp = try solveRelaxationEx(m, lp_options, parent_basis, warm_drift_retry), .dual_basis = null };
}
fn closesGap(lower: f64, upper: f64, tolerance: f64) bool {
    if (!std.math.isFinite(lower) or !std.math.isFinite(upper)) return false;
    var gap = cert.Sum{};
    gap.add(upper, 1);
    gap.add(-lower, 1);
    gap.add(-tolerance, 1);
    return gap.nonPositive();
}
fn effectiveDual(r: model.Row, y: f64) f64 {
    if (y > 0 and std.math.isFinite(r.lower)) return y;
    if (y < 0 and std.math.isFinite(r.upper)) return y;
    return 0;
}
/// A source-coordinate box/Lagrangian lower bound. Negative reduced costs are
/// charged at finite upper bounds, never dismissed by an unweighted tolerance.
fn relaxationBound(m: *const model.Model, lp: *const model.LpSolution) !f64 {
    if (lp.status == .infeasible) return model.inf;
    if (lp.status != .optimal) return -model.inf;
    if (lp.y.len != m.constraints.items.len) return error.UncertifiedRelaxationBound;
    const residuals = try m.allocator.alloc(cert.Sum, m.variables.items.len);
    defer m.allocator.free(residuals);
    for (residuals, m.variables.items) |*sum, v| {
        sum.* = .{};
        sum.add(v.cost, 1);
    }
    var bound = cert.Sum{};
    bound.add(m.objective_offset, 1);
    for (m.constraints.items, lp.y) |r, weight| {
        if (!std.math.isFinite(weight)) return error.UncertifiedRelaxationBound;
        const y = effectiveDual(r, weight);
        if (y == 0) continue;
        bound.add(y, if (y > 0) r.lower else r.upper);
        for (r.terms) |t| residuals[t.variable].add(-y, t.coefficient);
    }
    for (residuals, m.variables.items) |sum, v| {
        if (!sum.valid) return error.UncertifiedRelaxationBound;
        if (sum.zero()) continue;
        const endpoint = if (sum.negative) v.upper else v.lower;
        if (!std.math.isFinite(endpoint)) return -model.inf;
        bound.merge(model.scaleProductSum(sum, endpoint));
    }
    return cut_math.roundLower(bound) orelse error.UncertifiedRelaxationBound;
}
fn relaxationBoundForNode(m: *const model.Model, lp: *const model.LpSolution, o: Options, dual_stats: *rational_dual.Stats) !f64 {
    if (lp.status == .infeasible) {
        if (o.exact_dual_bound) {
            if (rational_dual.certifyInfeasibleLp(m.allocator, m, lp, o.exact_dual_options, dual_stats)) |*cert_const| {
                var c = cert_const.*;
                c.deinit();
            } else |err| {
                if (err == error.OutOfMemory) return err;
            }
        }
        return model.inf;
    }
    if (lp.status != .optimal) return -model.inf;
    const float_bound: ?f64 = relaxationBound(m, lp) catch |err| switch (err) {
        error.UncertifiedRelaxationBound => null,
        else => return err,
    };
    if (!o.exact_dual_bound) return float_bound orelse error.UncertifiedRelaxationBound;
    if (rational_dual.certifyLp(m.allocator, m, lp, o.exact_dual_options, dual_stats)) |*exact_const| {
        var exact = exact_const.*;
        defer exact.deinit();
        return if (float_bound) |fb| @max(fb, exact.lower_bound) else exact.lower_bound;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        return float_bound orelse error.UncertifiedRelaxationBound;
    }
}
fn isIntegral(m: *const model.Model, lp: *const model.LpSolution) bool {
    if (lp.status != .optimal or lp.x.len != m.variables.items.len) return false;
    for (lp.x, m.variables.items) |v, b| if (b.kind != .continuous) {
        if (!std.math.isFinite(v) or v != @round(v)) return false;
        if (b.kind == .binary and v != 0 and v != 1) return false;
    };
    return true;
}
fn allIntegersFixed(m: *const model.Model, rounded: []const f64) bool {
    if (m.variables.items.len != rounded.len) return false;
    for (m.variables.items, rounded) |v, t| if (v.kind != .continuous) {
        if (v.lower != t or v.upper != t) return false;
    };
    return true;
}
fn gmiClockNow(o: exact_gmi.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn gmiElapsed(o: exact_gmi.Options, start: i128) u64 {
    return clock_guard.elapsedNs(gmiClockNow(o), start);
}
fn coverClockNow(o: exact_cover.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn coverElapsed(o: exact_cover.Options, start: i128) u64 {
    return clock_guard.elapsedNs(coverClockNow(o), start);
}
fn mirClockNow(o: exact_mir.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn mirElapsed(o: exact_mir.Options, start: i128) u64 {
    return clock_guard.elapsedNs(mirClockNow(o), start);
}
fn aggrCutsClockNow(o: exact_aggr_cuts.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn aggrCutsElapsed(o: exact_aggr_cuts.Options, start: i128) u64 {
    return clock_guard.elapsedNs(aggrCutsClockNow(o), start);
}
fn zeroHalfCutsClockNow(o: exact_zero_half.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn zeroHalfCutsElapsed(o: exact_zero_half.Options, start: i128) u64 {
    return clock_guard.elapsedNs(zeroHalfCutsClockNow(o), start);
}
fn rcFixClockNow(o: exact_rc_fix.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn rcFixElapsed(o: exact_rc_fix.Options, start: i128) u64 {
    return clock_guard.elapsedNs(rcFixClockNow(o), start);
}
fn heuristicClockNow(o: exact_heuristic.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn heuristicElapsed(o: exact_heuristic.Options, start: i128) u64 {
    return clock_guard.elapsedNs(heuristicClockNow(o), start);
}
fn lnsClockNow(o: exact_lns.Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}
fn lnsElapsed(o: exact_lns.Options, start: i128) u64 {
    return clock_guard.elapsedNs(lnsClockNow(o), start);
}
fn stageBudgetExceeded(opts: anytype, start: i128) bool {
    const max_time_ns: ?u64 = if (@hasField(@TypeOf(opts), "max_time_ns")) opts.max_time_ns else null;
    return GuardedClock.budgetExceeded(opts.clock, max_time_ns, start);
}
/// Pure cut formulas are exposed for independent validation and future tableau separation.
/// GMI for x_B=b-sum a_j x_j, x>=0, x_B integer. Returns normalized coefficients.
pub fn gmiCoefficient(a: f64, b: f64, integer: bool) f64 {
    const f = b - @floor(b);
    if (f < 1e-9 or f > 1 - 1e-9) return 0;
    if (integer) {
        const t = a - @floor(a);
        return if (t <= f) t / f else (1 - t) / (1 - f);
    }
    return if (a >= 0) a / f else -a / (1 - f);
}
/// MIR coefficient of integer column in sum a_j x_j >= b, x>=0.
pub fn mirCoefficient(a: f64, b: f64) f64 {
    const f = b - @floor(b);
    return @floor(a) + @max(0, (a - @floor(a) - f) / (1 - f));
}
fn coverCuts(m: *model.Model) !usize {
    const g = m.allocator;
    const initial = m.constraints.items.len;
    var count: usize = 0;
    var cover: std.ArrayList(model.Term) = .empty;
    defer cover.deinit(g);
    for (0..initial) |ri| {
        const r = m.constraints.items[ri];
        if (!std.math.isFinite(r.upper) or r.upper < 0) continue;
        cover.clearRetainingCapacity();
        var sum = cert.Sum{};
        sum.add(-r.upper, 1);
        var valid = true;
        // Repeated terms would invalidate a binary cover; reject them.
        for (r.terms, 0..) |t, k| {
            const v = m.variables.items[t.variable];
            if (!std.math.isFinite(t.coefficient) or t.coefficient <= 0 or v.kind != .binary or v.lower < 0 or v.upper > 1) {
                valid = false;
                break;
            }
            for (r.terms[0..k]) |u| if (u.variable == t.variable) {
                valid = false;
            };
        }
        if (!valid) continue;
        for (r.terms) |t| {
            try cover.append(g, t);
            sum.add(t.coefficient, 1);
            if (sum.valid and !sum.negative and !sum.zero()) break;
        }
        if (!sum.valid or sum.negative or sum.zero()) continue;
        var k = cover.items.len;
        while (k > 0) {
            k -= 1;
            var reduced = sum;
            reduced.add(-cover.items[k].coefficient, 1);
            if (reduced.valid and !reduced.negative and !reduced.zero()) {
                sum = reduced;
                _ = cover.orderedRemove(k);
            }
        }
        for (cover.items) |*t| t.coefficient = 1;
        _ = try m.addConstraint(cover.items, -model.inf, @as(f64, @floatFromInt(cover.items.len - 1)));
        count += 1;
    }
    return count;
}
/// GMI requires an exact source/tableau identity; MIR uses exact source rows.
/// Both directions are weakened outward, retaining every nonzero coefficient.
fn mixedCuts(m: *model.Model, lp: *const model.LpSolution, limit: usize) !usize {
    if (lp.status != .optimal or lp.proof.basis == null or lp.proof.basis.?.tableau.len == 0 or !cut_math.canonicalExact(m, lp)) return 0;
    const c = lp.canonical;
    const n = c.n;
    const g = m.allocator;
    const coefficients = try g.alloc(f64, n);
    defer g.free(coefficients);
    const basis = lp.proof.basis.?;
    const gamma = try g.alloc(f64, basis.nonbasic.len);
    defer g.free(gamma);
    const weights = try g.alloc(f64, c.m);
    defer g.free(weights);
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    var count: usize = 0;
    const width = n + 2;
    gmi: for (basis.basic, 0..) |id, row| {
        if (count >= limit) break;
        if (id < 0 or id >= n or m.variables.items[@intCast(id)].kind == .continuous or !cut_math.tableauExact(lp, row, weights)) continue;
        const b = basis.tableau[row * width + n + 1];
        if (b < 0 or b == @floor(b)) continue;
        @memset(gamma, 0);
        var rhs = cert.Sum{};
        rhs.add(1, 1);
        for (basis.nonbasic, 0..) |nonbasic, col| {
            if (nonbasic < 0) continue;
            const integer = nonbasic < n and m.variables.items[@intCast(nonbasic)].kind != .continuous;
            gamma[col] = cut_math.gmiUpper(basis.tableau[row * width + col], b, integer) orelse continue :gmi;
            if (nonbasic >= n) {
                const r: usize = @intCast(nonbasic - @as(i64, @intCast(n)));
                if (r >= c.m) continue :gmi;
                rhs.add(-gamma[col], c.b[r]);
            }
        }
        for (0..n) |j| {
            var coefficient = cert.Sum{};
            for (basis.nonbasic, gamma) |nonbasic, v| {
                if (nonbasic == j) coefficient.add(v, 1) else if (nonbasic >= n) {
                    const r: usize = @intCast(nonbasic - @as(i64, @intCast(n)));
                    coefficient.add(-v, c.a[r * n + j]);
                }
            }
            coefficients[j] = cut_math.roundUpper(coefficient) orelse continue :gmi;
            rhs.add(coefficients[j], m.variables.items[j].lower);
        }
        const lower = cut_math.roundLower(rhs) orelse continue;
        var violation = cert.Sum{};
        for (coefficients, lp.x) |a, x| violation.add(a, x);
        violation.add(-lower, 1);
        violation.add(1e-6, 1);
        if (!violation.valid or !violation.negative or violation.zero()) continue;
        terms.clearRetainingCapacity();
        for (coefficients, 0..) |a, j| if (a != 0) try terms.append(g, .{ .variable = j, .coefficient = a });
        _ = try m.addConstraint(terms.items, lower, model.inf);
        count += 1;
    }
    mir: for (c.b, 0..) |b, row| {
        if (count >= limit) break;
        if (b == @floor(b)) continue;
        var rhs = cert.Sum{};
        rhs.add(@floor(b), 1);
        for (m.variables.items, 0..) |v, j| {
            coefficients[j] = cut_math.mirLower(c.a[row * n + j], b, v.kind != .continuous) orelse continue :mir;
            rhs.add(coefficients[j], v.lower);
        }
        const upper = cut_math.roundUpper(rhs) orelse continue;
        var violation = cert.Sum{};
        for (coefficients, lp.x) |a, x| violation.add(a, x);
        violation.add(-upper, 1);
        violation.add(-1e-6, 1);
        if (!violation.valid or violation.negative or violation.zero()) continue;
        terms.clearRetainingCapacity();
        for (coefficients, 0..) |a, j| if (a != 0) try terms.append(g, .{ .variable = j, .coefficient = a });
        _ = try m.addConstraint(terms.items, -model.inf, upper);
        count += 1;
    }
    return count;
}
const Node = struct {
    m: model.Model,
    lp: ?model.LpSolution,
    dual_basis: ?dual_simplex.BoundedBasis = null,
    lower_bound: f64,
    relax_tolerance: f64,
    rc_cutoff_cap: f64 = model.inf,
    depth: usize,
    serial: usize,
    fn deinit(n: *Node) void {
        if (n.lp) |*l| l.deinit();
        if (n.dual_basis) |*db| db.deinit();
        n.m.deinit();
    }
};
inline fn effectiveNodeBound(n: *const Node) f64 {
    return if (n.rc_cutoff_cap == model.inf) n.lower_bound else @min(n.lower_bound, n.rc_cutoff_cap);
}
const Job = struct {
    m: *const model.Model,
    basis: ?*const simplex.Basis,
    dual_basis: ?*const dual_simplex.BoundedBasis = null,
    use_sparse_dual: bool = false,
    tolerance: f64,
    warm_drift_retry: bool = false,
    result: ?model.LpSolution = null,
    result_dual_basis: ?dual_simplex.BoundedBasis = null,
    dual_stats: dual_simplex.Stats = .{},
    err: ?anyerror = null,
    fn run(j: *Job) void {
        const res = solveNodeRelaxation(
            j.m,
            .{ .tolerance = j.tolerance },
            j.basis,
            j.dual_basis,
            j.use_sparse_dual,
            j.warm_drift_retry,
            &j.dual_stats,
        ) catch |err| {
            j.err = err;
            return;
        };
        j.result = res.lp;
        j.result_dual_basis = res.dual_basis;
    }
};
fn children(
    parent: *Node,
    var_id: usize,
    o: Options,
    serial: usize,
    dual_stats: *rational_dual.Stats,
    dual_reopt_stats: *dual_simplex.Stats,
    conflict_graph: ?*const exact_conflict.ConflictGraph,
    conflict_stats: *exact_conflict.Stats,
    implied_table: ?*const exact_implied_bounds.ImpliedBoundTable,
    implied_stats: *exact_implied_bounds.Stats,
) ![2]Node {
    const g = parent.m.allocator;
    var left = try parent.m.clone(g);
    errdefer left.deinit();
    var right = try parent.m.clone(g);
    errdefer right.deinit();
    const parent_lp = &parent.lp.?;
    const value = parent_lp.x[var_id];
    left.variables.items[var_id].upper = @min(left.variables.items[var_id].upper, @floor(value));
    right.variables.items[var_id].lower = @max(right.variables.items[var_id].lower, @ceil(value));

    var left_pruned = false;
    var right_pruned = false;
    if (conflict_graph) |cg| {
        if ((try exact_conflict.propagateNode(cg, &left, conflict_stats)) == .infeasible) left_pruned = true;
        if ((try exact_conflict.propagateNode(cg, &right, conflict_stats)) == .infeasible) right_pruned = true;
    }
    if (implied_table) |tbl| {
        if (!left_pruned and (try exact_implied_bounds.propagateNode(tbl, &left, implied_stats)) == .infeasible) left_pruned = true;
        if (!right_pruned and (try exact_implied_bounds.propagateNode(tbl, &right, implied_stats)) == .infeasible) right_pruned = true;
    }
    if (conflict_graph) |cg| {
        if (implied_table != null) {
            if (!left_pruned and (try exact_conflict.propagateNode(cg, &left, conflict_stats)) == .infeasible) left_pruned = true;
            if (!right_pruned and (try exact_conflict.propagateNode(cg, &right, conflict_stats)) == .infeasible) right_pruned = true;
        }
    }

    const basis = if (parent_lp.proof.basis) |*b| b else null;
    const p_dual_basis: ?*const dual_simplex.BoundedBasis = if (parent.dual_basis) |*db| db else null;
    const wdr = o.exact_mir or o.exact_aggr_cuts or o.exact_zero_half_cuts or o.exact_rc_fix or o.exact_coeff_tighten or o.exact_primal_heuristic or o.exact_rins_dins or o.exact_conflict_clique or o.exact_implied_bounds or o.use_sparse_dual_reopt or o.use_barrier_crossover_root;
    var jobs = [_]Job{
        .{ .m = &left, .basis = basis, .dual_basis = p_dual_basis, .use_sparse_dual = o.use_sparse_dual_reopt, .tolerance = parent.relax_tolerance, .warm_drift_retry = wdr },
        .{ .m = &right, .basis = basis, .dual_basis = p_dual_basis, .use_sparse_dual = o.use_sparse_dual_reopt, .tolerance = parent.relax_tolerance, .warm_drift_retry = wdr },
    };
    if (!left_pruned and !right_pruned) {
        if (o.threads > 1) {
            const thread = try std.Thread.spawn(.{}, Job.run, .{&jobs[0]});
            Job.run(&jobs[1]);
            thread.join();
        } else {
            Job.run(&jobs[0]);
            Job.run(&jobs[1]);
        }
    } else if (!left_pruned) {
        Job.run(&jobs[0]);
    } else if (!right_pruned) {
        Job.run(&jobs[1]);
    }
    errdefer for (&jobs) |*j| {
        if (j.result) |*r| r.deinit();
        if (j.result_dual_basis) |*db| db.deinit();
    };
    if (o.use_sparse_dual_reopt) {
        dual_simplex.mergeStats(dual_reopt_stats, jobs[0].dual_stats);
        dual_simplex.mergeStats(dual_reopt_stats, jobs[1].dual_stats);
    }
    for (jobs) |j| if (j.err) |err| return err;
    const left_bound = if (left_pruned) model.inf else try relaxationBoundForNode(&left, &jobs[0].result.?, o, dual_stats);
    const right_bound = if (right_pruned) model.inf else try relaxationBoundForNode(&right, &jobs[1].result.?, o, dual_stats);
    return .{
        .{ .m = left, .lp = if (left_pruned) null else jobs[0].result.?, .dual_basis = if (left_pruned) null else jobs[0].result_dual_basis, .lower_bound = left_bound, .relax_tolerance = parent.relax_tolerance, .rc_cutoff_cap = parent.rc_cutoff_cap, .depth = parent.depth + 1, .serial = serial },
        .{ .m = right, .lp = if (right_pruned) null else jobs[1].result.?, .dual_basis = if (right_pruned) null else jobs[1].result_dual_basis, .lower_bound = right_bound, .relax_tolerance = parent.relax_tolerance, .rc_cutoff_cap = parent.rc_cutoff_cap, .depth = parent.depth + 1, .serial = serial + 1 },
    };
}
// Timing callbacks are caller code. Keep the complete opt-in solve on an owned,
// stable source, including scheduling observations outside the exact separators.
const SolveClockGuard = struct {
    original: *const model.Model,
    snapshot: *const model.Model,
    mutated: bool = false,
    observers: []SolveClockSlot = &.{},

    fn matches(a: *const model.Model, b: *const model.Model) bool {
        if (a.variables.items.len != b.variables.items.len or
            a.constraints.items.len != b.constraints.items.len or
            a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or
            a.cones.items.len != 0 or b.cones.items.len != 0 or
            a.objective_sense != b.objective_sense or
            @as(u64, @bitCast(a.objective_offset)) != @as(u64, @bitCast(b.objective_offset))) return false;
        for (a.variables.items, b.variables.items) |av, bv| {
            if (av.kind != bv.kind or
                @as(u64, @bitCast(av.lower)) != @as(u64, @bitCast(bv.lower)) or
                @as(u64, @bitCast(av.upper)) != @as(u64, @bitCast(bv.upper)) or
                @as(u64, @bitCast(av.cost)) != @as(u64, @bitCast(bv.cost))) return false;
        }
        for (a.constraints.items, b.constraints.items) |ar, br| {
            if (ar.terms.len != br.terms.len or
                @as(u64, @bitCast(ar.lower)) != @as(u64, @bitCast(br.lower)) or
                @as(u64, @bitCast(ar.upper)) != @as(u64, @bitCast(br.upper))) return false;
            for (ar.terms, br.terms) |at, bt| {
                if (at.variable != bt.variable or
                    @as(u64, @bitCast(at.coefficient)) != @as(u64, @bitCast(bt.coefficient))) return false;
            }
        }
        return true;
    }

    fn check(guard: *@This()) bool {
        for (guard.observers) |*slot| {
            slot.observer.sync();
            guard.mutated = guard.mutated or slot.observer.mutated;
        }
        guard.mutated = guard.mutated or !matches(guard.snapshot, guard.original);
        return !guard.mutated;
    }

    fn validate(context: *anyopaque) bool {
        const guard: *@This() = @ptrCast(@alignCast(context));
        return guard.check();
    }
};

// Include structural presolve as well as every public exact-stage clock. The
// slots live at stable stack addresses for the complete solve and cleanup.
const option_clock_fields = .{
    "exact_zero_half_cuts_options", "exact_lns_options",                 "exact_rc_fix_options",
    "exact_heuristic_options",      "exact_aggr_cuts_options",           "exact_mir_options",
    "exact_gmi_options",            "exact_cover_options",               "exact_presolve_options",
    "exact_coeff_tighten_options",  "exact_conflict_options",            "exact_implied_bounds_options",
    "exact_dual_options",           "exact_structural_presolve_options",
};
const SolveClockSlot = struct {
    clock: clock_guard.Clock,
    observer: ObserverLatch,
    wrapped: GuardedClock,
};

pub fn solve(original: *const model.Model, o: Options) !Solution {
    var any_clock = false;
    inline for (option_clock_fields) |field| {
        any_clock = any_clock or @field(o, field).clock != null;
    }
    if (!any_clock) return solveInternal(original, o);
    if (o.threads == 0 or o.max_nodes == 0 or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidOptions;
    if (original.quadratic.items.len != 0 or original.cones.items.len != 0) return error.NotLinear;
    var snapshot = try original.clone(original.allocator);
    defer snapshot.deinit();
    var source_guard = SolveClockGuard{ .original = original, .snapshot = &snapshot };
    var slots: [option_clock_fields.len]SolveClockSlot = undefined;
    var used: usize = 0;
    var guarded_options = o;
    inline for (option_clock_fields) |field| {
        const opts = @field(o, field);
        const budget_ns: ?u64 = if (@hasField(@TypeOf(opts), "max_time_ns")) opts.max_time_ns else null;
        if (opts.clock) |c| {
            var index: usize = 0;
            while (index < used) : (index += 1) {
                if (slots[index].clock.context == c.context and slots[index].clock.now == c.now) break;
            }
            if (index == used) {
                const slot = &slots[index];
                slot.clock = .{ .context = c.context, .now = c.now };
                slot.observer = ObserverLatch.linkShared(GuardedClock.upstream(c), budget_ns);
                slot.wrapped = .{
                    .inner = slot.clock,
                    .observer = &slot.observer,
                    .validation_context = &source_guard,
                    .validate = SolveClockGuard.validate,
                };
                used += 1;
            } else if (budget_ns) |budget| {
                // One caller clock has one deadline, the tightest registered budget.
                slots[index].observer.budget_ns = @min(slots[index].observer.budget_ns orelse budget, budget);
            }
            @field(guarded_options, field).clock = .{ .context = &slots[index].wrapped, .now = GuardedClock.now };
        }
    }
    source_guard.observers = slots[0..used];
    if (!source_guard.check()) return error.SourceMutated;
    var result = solveInternal(&snapshot, guarded_options) catch |err| {
        for (slots[0..used]) |*slot| slot.observer.stop();
        if (!source_guard.check()) return error.SourceMutated;
        return err;
    };
    errdefer result.deinit();
    if (!source_guard.check()) return error.SourceMutated;
    return result;
}

fn solveInternal(original: *const model.Model, o: Options) !Solution {
    if (o.threads == 0 or o.max_nodes == 0 or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidOptions;
    if (original.quadratic.items.len != 0 or original.cones.items.len != 0) return error.NotLinear;
    const g = original.allocator;
    var struct_presolve_stats = exact_presolve.Stats{};
    if (o.exact_structural_presolve) {
        var pre_opts = o.exact_structural_presolve_options;
        pre_opts.relax_integrality = false;
        var pre_opt: ?exact_presolve.Result = exact_presolve.presolve(g, original, pre_opts, &struct_presolve_stats) catch |err| switch (err) {
            error.OutOfMemory, error.SourceMutated => return err,
            else => null,
        };
        if (pre_opt) |*pre| {
            defer pre.deinit();
            if (pre.status == .infeasible) {
                const x_inf = try g.alloc(f64, original.variables.items.len);
                @memset(x_inf, 0.0);
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .x = x_inf,
                    .objective = model.inf,
                    .best_bound = model.inf,
                    .nodes = 0,
                    .cuts = 0,
                    .exact_structural_presolve_stats = struct_presolve_stats,
                };
            }
            if (pre.status == .reduced) {
                var red_opts = o;
                red_opts.exact_structural_presolve = false;
                const red_res = solveCore(&pre.reduced, red_opts) catch |err| switch (err) {
                    error.OutOfMemory, error.SourceMutated => return err,
                    else => null,
                };
                if (red_res) |red_val| {
                    var red_sol = red_val;
                    defer red_sol.deinit();
                    if (red_sol.status == .infeasible) {
                        const x_inf = try g.alloc(f64, original.variables.items.len);
                        @memset(x_inf, 0.0);
                        return .{
                            .allocator = g,
                            .status = .infeasible,
                            .x = x_inf,
                            .objective = model.inf,
                            .best_bound = model.inf,
                            .nodes = red_sol.nodes,
                            .cuts = red_sol.cuts,
                            .exact_presolve_stats = red_sol.exact_presolve_stats,
                            .exact_coeff_tighten_stats = red_sol.exact_coeff_tighten_stats,
                            .exact_conflict_stats = red_sol.exact_conflict_stats,
                            .exact_implied_bounds_stats = red_sol.exact_implied_bounds_stats,
                            .exact_heuristic_stats = red_sol.exact_heuristic_stats,
                            .exact_lns_stats = red_sol.exact_lns_stats,
                            .exact_cover_stats = red_sol.exact_cover_stats,
                            .exact_mir_stats = red_sol.exact_mir_stats,
                            .exact_aggr_cuts_stats = red_sol.exact_aggr_cuts_stats,
                            .exact_zero_half_cuts_stats = red_sol.exact_zero_half_cuts_stats,
                            .exact_rc_fix_stats = red_sol.exact_rc_fix_stats,
                            .exact_gmi_stats = red_sol.exact_gmi_stats,
                            .exact_dual_stats = red_sol.exact_dual_stats,
                            .dual_reopt_stats = red_sol.dual_reopt_stats,
                            .barrier_root_stats = red_sol.barrier_root_stats,
                            .exact_structural_presolve_stats = struct_presolve_stats,
                        };
                    }
                    if (red_sol.status == .optimal) {
                        const x_orig_opt = pre.postsolvePrimal(g, red_sol.x) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            else => null,
                        };
                        if (x_orig_opt) |x_orig| {
                            var xo_owned = true;
                            errdefer if (xo_owned) g.free(x_orig);
                            if (feasible(original, x_orig, 0.0, true)) {
                                if (objective(original, x_orig)) |obj| {
                                    if (red_sol.best_bound <= obj + o.tolerance * (1.0 + @abs(obj)) and
                                        closesGap(red_sol.best_bound, obj, o.tolerance))
                                    {
                                        xo_owned = false;
                                        return .{
                                            .allocator = g,
                                            .status = .optimal,
                                            .x = x_orig,
                                            .objective = obj,
                                            .best_bound = @min(red_sol.best_bound, obj),
                                            .nodes = red_sol.nodes,
                                            .cuts = red_sol.cuts,
                                            .exact_presolve_stats = red_sol.exact_presolve_stats,
                                            .exact_coeff_tighten_stats = red_sol.exact_coeff_tighten_stats,
                                            .exact_conflict_stats = red_sol.exact_conflict_stats,
                                            .exact_implied_bounds_stats = red_sol.exact_implied_bounds_stats,
                                            .exact_heuristic_stats = red_sol.exact_heuristic_stats,
                                            .exact_lns_stats = red_sol.exact_lns_stats,
                                            .exact_cover_stats = red_sol.exact_cover_stats,
                                            .exact_mir_stats = red_sol.exact_mir_stats,
                                            .exact_aggr_cuts_stats = red_sol.exact_aggr_cuts_stats,
                                            .exact_zero_half_cuts_stats = red_sol.exact_zero_half_cuts_stats,
                                            .exact_rc_fix_stats = red_sol.exact_rc_fix_stats,
                                            .exact_gmi_stats = red_sol.exact_gmi_stats,
                                            .exact_dual_stats = red_sol.exact_dual_stats,
                                            .dual_reopt_stats = red_sol.dual_reopt_stats,
                                            .barrier_root_stats = red_sol.barrier_root_stats,
                                            .exact_structural_presolve_stats = struct_presolve_stats,
                                        };
                                    }
                                }
                            }
                            g.free(x_orig);
                            xo_owned = false;
                        }
                    }
                }
                struct_presolve_stats.postsolve_fallbacks += 1;
            }
        }
    }
    var result = try solveCore(original, o);
    result.exact_structural_presolve_stats = struct_presolve_stats;
    return result;
}

fn solveCore(original: *const model.Model, o: Options) !Solution {
    const g = original.allocator;
    var queue: std.ArrayList(Node) = .empty;
    defer {
        for (queue.items) |*n| n.deinit();
        queue.deinit(g);
    }
    const x = try g.alloc(f64, original.variables.items.len);
    errdefer g.free(x);
    @memset(x, 0);
    var cuts: usize = 0;
    var presolve_stats = rational_presolve.Stats{};
    var coeff_tighten_stats = exact_coeff_tighten.Stats{};
    var conflict_stats = exact_conflict.Stats{};
    var implied_bounds_stats = exact_implied_bounds.Stats{};
    var heuristic_stats = exact_heuristic.Stats{};
    var lns_stats = exact_lns.Stats{};
    var cover_stats = exact_cover.Stats{};
    var mir_stats = exact_mir.Stats{};
    var aggr_cuts_stats = exact_aggr_cuts.Stats{};
    var zero_half_cuts_stats = exact_zero_half.Stats{};
    var rc_fix_stats = exact_rc_fix.Stats{};
    var exact_stats = exact_gmi.Stats{};
    var dual_stats = rational_dual.Stats{};
    var dual_reopt_stats = dual_simplex.Stats{};
    var barrier_root_stats = crossover.Stats{};
    const gmi_start = if (o.exact_gmi) gmiClockNow(o.exact_gmi_options) else 0;
    const mir_start = if (o.exact_mir) mirClockNow(o.exact_mir_options) else 0;
    const aggr_cuts_start = if (o.exact_aggr_cuts) aggrCutsClockNow(o.exact_aggr_cuts_options) else 0;
    const zero_half_cuts_start = if (o.exact_zero_half_cuts) zeroHalfCutsClockNow(o.exact_zero_half_cuts_options) else 0;
    const rc_fix_start = if (o.exact_rc_fix) rcFixClockNow(o.exact_rc_fix_options) else 0;
    const heuristic_start = if (o.exact_primal_heuristic) heuristicClockNow(o.exact_heuristic_options) else 0;
    const lns_start = if (o.exact_rins_dins) lnsClockNow(o.exact_lns_options) else 0;
    var root_lp_x_owned: ?[]f64 = null;
    defer if (root_lp_x_owned) |rx| g.free(rx);
    var conflict_graph_owned: ?exact_conflict.ConflictGraph = null;
    defer if (conflict_graph_owned) |*cg| cg.deinit();
    var implied_table_owned: ?exact_implied_bounds.ImpliedBoundTable = null;
    defer if (implied_table_owned) |*tbl| tbl.deinit();
    var rc_base_owned: ?model.Model = null;
    defer if (rc_base_owned) |*rcb| rcb.deinit();
    var rc_base: *const model.Model = original;
    var bound: f64 = model.inf;
    {
        var root = try original.clone(g);
        errdefer root.deinit();
        if (o.exact_presolve or o.exact_probe) {
            var popts = o.exact_presolve_options;
            if (o.exact_probe) popts.probe_binary = true;
            var pres = try rational_presolve.presolve(g, original, popts, &presolve_stats);
            defer pres.deinit();
            if (pres.status == .infeasible) {
                if (o.exact_dual_bound and pres.farkas != null) {
                    dual_stats.farkas_attempted += 1;
                    dual_stats.farkas_certified += 1;
                    if (pres.farkas.?.kind == .linear) dual_stats.farkas_from_candidate += 1 else dual_stats.farkas_from_bounds += 1;
                }
                root.deinit();
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .x = x,
                    .objective = model.inf,
                    .best_bound = model.inf,
                    .nodes = 0,
                    .cuts = 0,
                    .exact_presolve_stats = presolve_stats,
                    .exact_coeff_tighten_stats = coeff_tighten_stats,
                    .exact_heuristic_stats = heuristic_stats,
                    .exact_lns_stats = lns_stats,
                    .exact_cover_stats = cover_stats,
                    .exact_mir_stats = mir_stats,
                    .exact_aggr_cuts_stats = aggr_cuts_stats,
                    .exact_zero_half_cuts_stats = zero_half_cuts_stats,
                    .exact_rc_fix_stats = rc_fix_stats,
                    .exact_gmi_stats = exact_stats,
                    .exact_dual_stats = dual_stats,
                };
            }
            if (pres.status == .tightened) {
                for (root.variables.items, pres.tightened.variables.items) |*dst, src| {
                    dst.lower = src.lower;
                    dst.upper = src.upper;
                }
            }
        }
        for (root.variables.items) |*v| if (v.kind != .continuous) {
            v.lower = @ceil(v.lower);
            v.upper = @floor(v.upper);
            if (v.kind == .binary) {
                v.lower = @max(0, v.lower);
                v.upper = @min(1, v.upper);
            }
        };
        if (o.exact_coeff_tighten) {
            const ct_status = try exact_coeff_tighten.tightenInPlace(&root, o.exact_coeff_tighten_options, &coeff_tighten_stats);
            if (ct_status == .tightened and o.exact_rc_fix) {
                rc_base_owned = try root.clone(g);
                rc_base = &rc_base_owned.?;
            }
        }
        if (o.exact_implied_bounds) {
            var ib_infeas = false;
            if (exact_implied_bounds.buildTable(g, &root, o.exact_implied_bounds_options, &implied_bounds_stats)) |tbl| {
                implied_table_owned = tbl;
                if ((try exact_implied_bounds.applyGlobalBounds(&implied_table_owned.?, &root, &implied_bounds_stats)) == .infeasible) {
                    ib_infeas = true;
                }
            } else |err| {
                if (err == error.InfeasibleBounds) {
                    ib_infeas = true;
                } else if (err == error.OutOfMemory or err == error.SourceMutated) {
                    return err;
                }
            }
            if (ib_infeas) {
                root.deinit();
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .x = x,
                    .objective = model.inf,
                    .best_bound = model.inf,
                    .nodes = 0,
                    .cuts = 0,
                    .exact_presolve_stats = presolve_stats,
                    .exact_coeff_tighten_stats = coeff_tighten_stats,
                    .exact_conflict_stats = conflict_stats,
                    .exact_implied_bounds_stats = implied_bounds_stats,
                    .exact_heuristic_stats = heuristic_stats,
                    .exact_cover_stats = cover_stats,
                    .exact_mir_stats = mir_stats,
                    .exact_aggr_cuts_stats = aggr_cuts_stats,
                    .exact_zero_half_cuts_stats = zero_half_cuts_stats,
                    .exact_rc_fix_stats = rc_fix_stats,
                    .exact_gmi_stats = exact_stats,
                    .exact_dual_stats = dual_stats,
                };
            }
        }
        if (o.exact_conflict_clique) {
            var cg_infeas = false;
            if (exact_conflict.buildGraph(g, &root, o.exact_conflict_options, &conflict_stats)) |cg| {
                conflict_graph_owned = cg;
                if ((try exact_conflict.applyUnaryFixings(&conflict_graph_owned.?, &root, &conflict_stats)) == .infeasible) {
                    cg_infeas = true;
                } else if ((try exact_conflict.propagateNode(&conflict_graph_owned.?, &root, &conflict_stats)) == .infeasible) {
                    cg_infeas = true;
                }
            } else |err| {
                if (err == error.InfeasibleBounds) {
                    cg_infeas = true;
                } else if (err == error.OutOfMemory or err == error.SourceMutated) {
                    return err;
                }
            }
            if (cg_infeas) {
                root.deinit();
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .x = x,
                    .objective = model.inf,
                    .best_bound = model.inf,
                    .nodes = 0,
                    .cuts = 0,
                    .exact_presolve_stats = presolve_stats,
                    .exact_coeff_tighten_stats = coeff_tighten_stats,
                    .exact_conflict_stats = conflict_stats,
                    .exact_implied_bounds_stats = implied_bounds_stats,
                    .exact_heuristic_stats = heuristic_stats,
                    .exact_lns_stats = lns_stats,
                    .exact_cover_stats = cover_stats,
                    .exact_mir_stats = mir_stats,
                    .exact_aggr_cuts_stats = aggr_cuts_stats,
                    .exact_zero_half_cuts_stats = zero_half_cuts_stats,
                    .exact_rc_fix_stats = rc_fix_stats,
                    .exact_gmi_stats = exact_stats,
                    .exact_dual_stats = dual_stats,
                };
            }
        }
        cuts = if (o.cuts) try coverCuts(&root) else 0;
        const lp_options = relaxationOptions(original, if (o.cuts) .dictionary else .revised);
        const root_res = try solveRootRelaxation(&root, lp_options, o, &barrier_root_stats, &dual_reopt_stats);
        var relax = root_res.lp;
        var root_dual_basis = root_res.dual_basis;
        errdefer relax.deinit();
        errdefer if (root_dual_basis) |*db| db.deinit();
        if (o.cuts) for (0..o.cut_rounds) |_| {
            const added = try mixedCuts(&root, &relax, 8);
            if (added == 0) break;
            cuts += added;
            const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
            const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
            relax.deinit();
            if (root_dual_basis) |*db| db.deinit();
            relax = fresh.lp;
            root_dual_basis = fresh.dual_basis;
        };
        if (o.exact_implied_bounds and o.exact_implied_bounds_max_rounds > 0 and implied_table_owned != null) {
            for (0..o.exact_implied_bounds_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    implied_bounds_stats.stopped_budget += 1;
                    break;
                }
                if (GuardedClock.upstreamExpired(o.exact_implied_bounds_options.clock)) {
                    implied_bounds_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_implied_bounds_options.max_total_cuts -| implied_bounds_stats.admitted;
                const limit = @min(o.exact_implied_bounds_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    implied_bounds_stats.stopped_budget += 1;
                    break;
                }
                implied_bounds_stats.rounds += 1;
                const added = try exact_implied_bounds.separateWithTable(&root, &implied_table_owned.?, &relax, limit, o.exact_implied_bounds_options, &implied_bounds_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_conflict_clique and o.exact_conflict_max_rounds > 0 and conflict_graph_owned != null) {
            for (0..o.exact_conflict_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    conflict_stats.stopped_budget += 1;
                    break;
                }
                if (GuardedClock.upstreamExpired(o.exact_conflict_options.clock)) {
                    conflict_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_conflict_options.max_total_cuts -| conflict_stats.admitted;
                const limit = @min(o.exact_conflict_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    conflict_stats.stopped_budget += 1;
                    break;
                }
                conflict_stats.rounds += 1;
                const added = try exact_conflict.separateWithGraph(&root, &conflict_graph_owned.?, &relax, limit, o.exact_conflict_options, &conflict_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_cover and o.exact_cover_max_rounds > 0) {
            const cov_start = coverClockNow(o.exact_cover_options);
            for (0..o.exact_cover_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    cover_stats.stopped_budget += 1;
                    break;
                }
                if (stageBudgetExceeded(o.exact_cover_options, cov_start)) {
                    cover_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_cover_options.max_total_cuts -| cover_stats.admitted;
                const limit = @min(o.exact_cover_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    cover_stats.stopped_budget += 1;
                    break;
                }
                cover_stats.rounds += 1;
                const added = try exact_cover.separate(&root, &relax, limit, o.exact_cover_options, &cover_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_mir and o.exact_mir_max_rounds > 0) {
            for (0..o.exact_mir_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    mir_stats.stopped_budget += 1;
                    break;
                }
                if (stageBudgetExceeded(o.exact_mir_options, mir_start)) {
                    mir_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_mir_options.max_total_cuts -| mir_stats.admitted;
                const limit = @min(o.exact_mir_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    mir_stats.stopped_budget += 1;
                    break;
                }
                mir_stats.rounds += 1;
                const added = try exact_mir.separate(&root, &relax, limit, o.exact_mir_options, &mir_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_aggr_cuts and o.exact_aggr_cuts_max_rounds > 0) {
            for (0..o.exact_aggr_cuts_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    aggr_cuts_stats.stopped_budget += 1;
                    break;
                }
                if (stageBudgetExceeded(o.exact_aggr_cuts_options, aggr_cuts_start)) {
                    aggr_cuts_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_aggr_cuts_options.max_total_cuts -| aggr_cuts_stats.admitted;
                const limit = @min(o.exact_aggr_cuts_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    aggr_cuts_stats.stopped_budget += 1;
                    break;
                }
                aggr_cuts_stats.rounds += 1;
                const added = try exact_aggr_cuts.separateVerifiedOnOriginal(&root, original, &relax, limit, o.exact_aggr_cuts_options, &aggr_cuts_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_zero_half_cuts and o.exact_zero_half_cuts_max_rounds > 0) {
            for (0..o.exact_zero_half_cuts_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    zero_half_cuts_stats.stopped_budget += 1;
                    break;
                }
                if (stageBudgetExceeded(o.exact_zero_half_cuts_options, zero_half_cuts_start)) {
                    zero_half_cuts_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_zero_half_cuts_options.max_total_cuts -| zero_half_cuts_stats.admitted;
                const limit = @min(o.exact_zero_half_cuts_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    zero_half_cuts_stats.stopped_budget += 1;
                    break;
                }
                zero_half_cuts_stats.rounds += 1;
                const added = try exact_zero_half.separateVerifiedOnOriginal(&root, original, &relax, limit, o.exact_zero_half_cuts_options, &zero_half_cuts_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_gmi and o.exact_gmi_max_rounds > 0) {
            for (0..o.exact_gmi_max_rounds) |round| {
                if (relax.status != .optimal or isIntegral(&root, &relax)) break;
                if (round > 0 and round >= o.max_nodes) {
                    exact_stats.stopped_budget += 1;
                    break;
                }
                if (stageBudgetExceeded(o.exact_gmi_options, gmi_start)) {
                    exact_stats.stopped_budget += 1;
                    break;
                }
                const remaining = o.exact_gmi_options.max_total_cuts -| exact_stats.admitted;
                const limit = @min(o.exact_gmi_options.max_cuts_per_round, remaining);
                if (limit == 0) {
                    exact_stats.stopped_budget += 1;
                    break;
                }
                exact_stats.rounds += 1;
                const added = try exact_gmi.separate(&root, &relax, limit, o.exact_gmi_options, &exact_stats);
                if (added == 0) break;
                cuts += added;
                const rdb_ptr: ?*const dual_simplex.BoundedBasis = if (root_dual_basis) |*db| db else null;
                const fresh = try solveNodeRelaxation(&root, lp_options, null, rdb_ptr, o.use_sparse_dual_reopt, true, &dual_reopt_stats);
                relax.deinit();
                if (root_dual_basis) |*db| db.deinit();
                relax = fresh.lp;
                root_dual_basis = fresh.dual_basis;
            }
        }
        if (o.exact_rins_dins and relax.status == .optimal) {
            root_lp_x_owned = try g.dupe(f64, relax.x);
        }
        const root_bound = try relaxationBoundForNode(&root, &relax, o, &dual_stats);
        try queue.append(g, .{ .m = root, .lp = relax, .dual_basis = root_dual_basis, .lower_bound = root_bound, .relax_tolerance = lp_options.tolerance, .depth = 0, .serial = 0 });
    }
    var incumbent = model.inf;
    var nodes: usize = 1;
    var serial: usize = 1;
    const costs = try g.alloc(f64, x.len);
    defer g.free(costs);
    @memset(costs, 1);
    const observations = try g.alloc(usize, x.len);
    defer g.free(observations);
    @memset(observations, 0);
    const nvars = x.len;
    const directional = o.branching != .most_fractional;
    const down_costs = try g.alloc(f64, if (directional) nvars else 0);
    defer g.free(down_costs);
    const up_costs = try g.alloc(f64, if (directional) nvars else 0);
    defer g.free(up_costs);
    const down_obs = try g.alloc(usize, if (directional) nvars else 0);
    defer g.free(down_obs);
    const up_obs = try g.alloc(usize, if (directional) nvars else 0);
    defer g.free(up_obs);
    if (directional) {
        @memset(down_costs, 0);
        @memset(up_costs, 0);
        @memset(down_obs, 0);
        @memset(up_obs, 0);
    }
    var bstate = BranchState{
        .costs = costs,
        .observations = observations,
        .down_costs = down_costs,
        .up_costs = up_costs,
        .down_obs = down_obs,
        .up_obs = up_obs,
        .gmi_start = gmi_start,
        .mir_start = mir_start,
        .aggr_cuts_start = aggr_cuts_start,
        .zero_half_cuts_start = zero_half_cuts_start,
        .rc_fix_start = rc_fix_start,
        .heuristic_start = heuristic_start,
        .lns_start = lns_start,
    };
    const cg_ptr: ?*const exact_conflict.ConflictGraph = if (conflict_graph_owned) |*cg| cg else null;
    const ib_ptr: ?*const exact_implied_bounds.ImpliedBoundTable = if (implied_table_owned) |*tbl| tbl else null;
    var result = try search(original, rc_base, o, g, &queue, x, &incumbent, &bound, &nodes, &serial, &bstate, &cuts, cg_ptr, &conflict_stats, ib_ptr, &implied_bounds_stats, &heuristic_stats, &lns_stats, root_lp_x_owned, &mir_stats, &aggr_cuts_stats, &zero_half_cuts_stats, &rc_fix_stats, &exact_stats, &dual_stats, &dual_reopt_stats);
    result.exact_presolve_stats = presolve_stats;
    result.exact_coeff_tighten_stats = coeff_tighten_stats;
    result.exact_conflict_stats = conflict_stats;
    result.exact_implied_bounds_stats = implied_bounds_stats;
    result.exact_heuristic_stats = heuristic_stats;
    result.exact_lns_stats = lns_stats;
    result.exact_cover_stats = cover_stats;
    result.exact_mir_stats = mir_stats;
    result.exact_aggr_cuts_stats = aggr_cuts_stats;
    result.exact_zero_half_cuts_stats = zero_half_cuts_stats;
    result.exact_rc_fix_stats = rc_fix_stats;
    result.exact_gmi_stats = exact_stats;
    result.exact_dual_stats = dual_stats;
    result.dual_reopt_stats = dual_reopt_stats;
    result.barrier_root_stats = barrier_root_stats;
    return result;
}
fn record(original: *const model.Model, candidate: []const f64, _: f64, x: []f64, incumbent: *f64) bool {
    if (!feasible(original, candidate, 0, true)) return false;
    const obj = objective(original, candidate) orelse return false;
    if (obj < incumbent.*) {
        incumbent.* = obj;
        @memcpy(x, candidate);
    }
    return true;
}
/// Bounded binary64-lattice incumbent search, never a feasibility tolerance.
/// Redundant exact cuts may move a floating LP vertex by a few ULPs. Search the
/// immediate predecessor/current/successor Cartesian box of at most 8 continuous
/// coordinates; integer coordinates stay fixed. Every trial must pass the same
/// exact source feasibility and outward objective checks as any other incumbent.
/// This heuristic may fail and never changes a lower bound or closes a node.
fn recordContinuousNeighbors(original: *const model.Model, reference: []const f64, x: []f64, incumbent: *f64) !bool {
    if (reference.len != original.variables.items.len) return false;
    var axes: [8]usize = undefined;
    var count: usize = 0;
    var trials: usize = 1;
    for (reference, original.variables.items, 0..) |v, b, j| {
        if (!std.math.isFinite(v)) return false;
        if (b.kind != .continuous) {
            if (v != @round(v)) return false;
        } else {
            if (count == axes.len) return false;
            axes[count] = j;
            count += 1;
            trials *= 3;
        }
    }
    if (count == 0) return false;
    const candidate = try original.allocator.dupe(f64, reference);
    defer original.allocator.free(candidate);
    for (0..trials) |trial| {
        var digits = trial;
        for (axes[0..count]) |j| {
            candidate[j] = switch (digits % 3) {
                0 => reference[j],
                1 => std.math.nextAfter(f64, reference[j], -model.inf),
                2 => std.math.nextAfter(f64, reference[j], model.inf),
                else => unreachable,
            };
            digits /= 3;
        }
        if (record(original, candidate, 0, x, incumbent)) return true;
    }
    return false;
}
/// L1 feasibility pump with integer fixing/continuous repair and deterministic
/// cycle diversification. It never changes the branch-and-bound proof bound.
fn pump(node: *const Node, original: *const model.Model, o: Options, x: []f64, incumbent: *f64) !void {
    const g = node.m.allocator;
    const n = original.variables.items.len;
    const target = try g.dupe(f64, node.lp.?.x);
    defer g.free(target);
    for (target, original.variables.items) |*v, b| if (b.kind != .continuous) {
        v.* = @round(v.*);
    };
    for (0..o.pump_iterations) |iteration| {
        {
            var fixed = try node.m.clone(g);
            defer fixed.deinit();
            for (fixed.variables.items, target) |*v, t| if (v.kind != .continuous) {
                v.lower = t;
                v.upper = t;
            };
            var repaired = try solveRelaxation(&fixed, .{ .tolerance = node.relax_tolerance }, null);
            defer repaired.deinit();
            if (repaired.status == .optimal and record(original, repaired.x, o.tolerance, x, incumbent)) return;
        }
        var distance = try node.m.clone(g);
        defer distance.deinit();
        distance.objective_offset = 0;
        for (distance.variables.items) |*v| v.cost = 0;
        for (original.variables.items, 0..) |v, j| if (v.kind != .continuous) {
            const d = try distance.addVar(0, model.inf, 1);
            _ = try distance.addConstraint(&.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = d, .coefficient = -1 } }, -model.inf, target[j]);
            _ = try distance.addConstraint(&.{ .{ .variable = j, .coefficient = -1 }, .{ .variable = d, .coefficient = -1 } }, -model.inf, -target[j]);
        };
        var relaxed = try solveRelaxation(&distance, .{ .tolerance = node.relax_tolerance }, null);
        defer relaxed.deinit();
        if (relaxed.status != .optimal) return;
        if (record(original, relaxed.x[0..n], o.tolerance, x, incumbent)) return;
        var repeated = true;
        var fractional: ?usize = null;
        var best: f64 = 0;
        for (target, original.variables.items, 0..) |*t, v, j| if (v.kind != .continuous) {
            const value = relaxed.x[j];
            const rounded = @round(value);
            if (rounded != t.*) repeated = false;
            t.* = rounded;
            const fraction = @abs(value - rounded);
            if (fraction > best) {
                best = fraction;
                fractional = j;
            }
        };
        if (repeated and fractional != null) {
            const j = fractional.?;
            target[j] = if (iteration % 2 == 0) @floor(relaxed.x[j]) else @ceil(relaxed.x[j]);
            if (target[j] == @round(relaxed.x[j])) target[j] = if (target[j] < relaxed.x[j]) @ceil(relaxed.x[j]) else @floor(relaxed.x[j]);
        }
    }
}
fn dive(node: *const Node, original: *const model.Model, o: Options, x: []f64, incumbent: *f64, dual_reopt_stats: *dual_simplex.Stats) !void {
    var m = try node.m.clone(node.m.allocator);
    defer m.deinit();
    const init_db: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
    const init_res = try solveNodeRelaxation(&m, .{ .tolerance = node.relax_tolerance }, null, init_db, o.use_sparse_dual_reopt, true, dual_reopt_stats);
    var lp = init_res.lp;
    var cur_db = init_res.dual_basis;
    defer lp.deinit();
    defer if (cur_db) |*db| db.deinit();
    for (0..16) |_| {
        if (lp.status != .optimal) return;
        if (record(original, lp.x, o.tolerance, x, incumbent)) return;
        var chosen: ?usize = null;
        var score: f64 = model.inf;
        for (lp.x, m.variables.items, 0..) |v, b, j| if (b.kind != .continuous) {
            const f = @abs(v - @round(v));
            if (f > o.tolerance and f < score) {
                chosen = j;
                score = f;
            }
        };
        if (chosen == null) return;
        const j = chosen.?;
        const target = @round(lp.x[j]);
        const v = &m.variables.items[j];
        if (target < lp.x[j]) v.upper = target else v.lower = target;
        const warm = if (lp.proof.basis) |*b| b else null;
        const warm_db: ?*const dual_simplex.BoundedBasis = if (cur_db) |*db| db else null;
        const wdr = o.exact_mir or o.exact_aggr_cuts or o.exact_zero_half_cuts or o.exact_rc_fix or o.exact_coeff_tighten or o.exact_primal_heuristic or o.exact_rins_dins or o.exact_conflict_clique or o.exact_implied_bounds or o.use_sparse_dual_reopt or o.use_barrier_crossover_root;
        const next = try solveNodeRelaxation(&m, .{ .tolerance = node.relax_tolerance }, warm, warm_db, o.use_sparse_dual_reopt, wdr, dual_reopt_stats);
        lp.deinit();
        if (cur_db) |*db| db.deinit();
        lp = next.lp;
        cur_db = next.dual_basis;
    }
}
const BranchState = struct {
    costs: []f64,
    observations: []usize,
    down_costs: []f64,
    up_costs: []f64,
    down_obs: []usize,
    up_obs: []usize,
    gmi_start: i128,
    mir_start: i128,
    aggr_cuts_start: i128,
    zero_half_cuts_start: i128,
    rc_fix_start: i128,
    heuristic_start: i128,
    lns_start: i128,

    fn avgDown(b: *const BranchState) f64 {
        var sum: f64 = 0;
        var cnt: usize = 0;
        for (b.down_costs, b.down_obs) |c, k| if (k > 0) {
            sum += c;
            cnt += 1;
        };
        return if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 1.0;
    }

    fn avgUp(b: *const BranchState) f64 {
        var sum: f64 = 0;
        var cnt: usize = 0;
        for (b.up_costs, b.up_obs) |c, k| if (k > 0) {
            sum += c;
            cnt += 1;
        };
        return if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 1.0;
    }

    fn productScore(d_down: f64, d_up: f64) f64 {
        const eps: f64 = 1e-6;
        return @max(d_down, eps) * @max(d_up, eps) + 1e-9 * (@min(d_down, d_up) + 0.1 * @max(d_down, d_up));
    }

    fn candidateScore(b: *const BranchState, j: usize, v: f64, avg_down: f64, avg_up: f64) f64 {
        const f_down = v - @floor(v);
        const f_up = @ceil(v) - v;
        const psi_d = if (b.down_obs[j] > 0) b.down_costs[j] else avg_down;
        const psi_u = if (b.up_obs[j] > 0) b.up_costs[j] else avg_up;
        return productScore(f_down * psi_d, f_up * psi_u);
    }

    fn observePair(b: *BranchState, j: usize, v: f64, parent_obj: f64, pair: *const [2]Node) f64 {
        const f_down = v - @floor(v);
        const f_up = @ceil(v) - v;
        const gain_down: f64 = if (pair[0].lp == null or pair[0].lp.?.status == .infeasible)
            1e6
        else if (std.math.isFinite(pair[0].lower_bound) and std.math.isFinite(parent_obj))
            @min(1e12, @max(0, pair[0].lower_bound - parent_obj))
        else
            0;
        const gain_up: f64 = if (pair[1].lp == null or pair[1].lp.?.status == .infeasible)
            1e6
        else if (std.math.isFinite(pair[1].lower_bound) and std.math.isFinite(parent_obj))
            @min(1e12, @max(0, pair[1].lower_bound - parent_obj))
        else
            0;
        if (f_down > 0) {
            b.down_obs[j] += 1;
            const unit_d = @min(1e12, gain_down / f_down);
            b.down_costs[j] = (b.down_costs[j] * @as(f64, @floatFromInt(b.down_obs[j] - 1)) + unit_d) / @as(f64, @floatFromInt(b.down_obs[j]));
        }
        if (f_up > 0) {
            b.up_obs[j] += 1;
            const unit_u = @min(1e12, gain_up / f_up);
            b.up_costs[j] = (b.up_costs[j] * @as(f64, @floatFromInt(b.up_obs[j] - 1)) + unit_u) / @as(f64, @floatFromInt(b.up_obs[j]));
        }
        return productScore(gain_down, gain_up);
    }
};

fn chooseBranchCandidate(node: *const Node, o: Options, bstate: *const BranchState) ?usize {
    const nlp = &(node.lp orelse return null);
    var chosen: ?usize = null;
    var score: f64 = -1;
    if (o.branching == .most_fractional) {
        for (nlp.x, node.m.variables.items, 0..) |v, b, j| {
            // Branch only when BOTH integer children strictly shrink the domain.
            // A tolerance-infeasible LP value just outside a bound would otherwise
            // regenerate an identical child forever (especially with pseudocosts).
            if (b.kind == .continuous or v == @round(v) or @floor(v) < b.lower or @ceil(v) > b.upper) continue;
            const distance = @abs(v - @round(v));
            const s = distance * bstate.costs[j];
            if (s > score) {
                score = s;
                chosen = j;
            }
        }
        return chosen;
    }
    const avg_d = bstate.avgDown();
    const avg_u = bstate.avgUp();
    for (nlp.x, node.m.variables.items, 0..) |v, b, j| {
        if (b.kind == .continuous or v == @round(v) or @floor(v) < b.lower or @ceil(v) > b.upper) continue;
        const s = bstate.candidateScore(j, v, avg_d, avg_u);
        if (s > score) {
            score = s;
            chosen = j;
        }
    }
    return chosen;
}

fn search(original: *const model.Model, rc_base: *const model.Model, o: Options, g: Allocator, queue: *std.ArrayList(Node), x: []f64, incumbent: *f64, bound: *f64, nodes: *usize, serial: *usize, bstate: *BranchState, cuts: *usize, conflict_graph: ?*const exact_conflict.ConflictGraph, conflict_stats: *exact_conflict.Stats, implied_table: ?*const exact_implied_bounds.ImpliedBoundTable, implied_stats: *exact_implied_bounds.Stats, heuristic_stats: *exact_heuristic.Stats, lns_stats: *exact_lns.Stats, root_lp_x: ?[]const f64, mir_stats: *exact_mir.Stats, aggr_cuts_stats: *exact_aggr_cuts.Stats, zero_half_cuts_stats: *exact_zero_half.Stats, rc_fix_stats: *exact_rc_fix.Stats, exact_stats: *exact_gmi.Stats, dual_stats: *rational_dual.Stats, dual_reopt_stats: *dual_simplex.Stats) !Solution {
    var status: Status = .optimal;
    while (queue.items.len > 0) {
        var best: usize = 0;
        for (queue.items, 0..) |n, i| {
            const old = queue.items[best];
            if ((o.diving and n.depth > old.depth) or (!o.diving and (n.lower_bound < old.lower_bound or (n.lower_bound == old.lower_bound and n.serial < old.serial)))) best = i;
        }
        var node = queue.orderedRemove(best);
        defer node.deinit();
        if (node.lp == null or node.lp.?.status == .infeasible) {
            if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
            continue;
        }

        // Opt-in bounded subtree node exact-MIR (depth in 1..exact_mir_node_max_depth).
        if (o.exact_mir and node.depth > 0 and node.depth <= o.exact_mir_node_max_depth and o.exact_mir_node_max_rounds > 0 and node.lp.?.status == .optimal) {
            if (!closesGap(node.lower_bound, incumbent.*, o.tolerance) and !isIntegral(&node.m, &node.lp.?)) {
                for (0..o.exact_mir_node_max_rounds) |_| {
                    if (node.lp.?.status != .optimal or isIntegral(&node.m, &node.lp.?)) break;
                    if (nodes.* >= o.max_nodes) {
                        mir_stats.stopped_budget += 1;
                        break;
                    }
                    if (stageBudgetExceeded(o.exact_mir_options, bstate.mir_start)) {
                        mir_stats.stopped_budget += 1;
                        break;
                    }
                    const remaining = o.exact_mir_options.max_total_cuts -| mir_stats.admitted;
                    const limit = @min(o.exact_mir_options.max_cuts_per_round, remaining);
                    if (limit == 0) {
                        mir_stats.stopped_budget += 1;
                        break;
                    }
                    mir_stats.rounds += 1;
                    mir_stats.node_rounds += 1;
                    const added = try exact_mir.separate(&node.m, &node.lp.?, limit, o.exact_mir_options, mir_stats);
                    if (added == 0) break;
                    mir_stats.node_admitted += added;
                    cuts.* += added;
                    const ndb: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
                    const fresh = try solveNodeRelaxation(&node.m, .{ .tolerance = node.relax_tolerance }, null, ndb, o.use_sparse_dual_reopt, true, dual_reopt_stats);
                    node.lp.?.deinit();
                    if (node.dual_basis) |*db| db.deinit();
                    node.lp = fresh.lp;
                    node.dual_basis = fresh.dual_basis;
                    nodes.* += 1;
                    if (node.lp.?.status == .infeasible) {
                        _ = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                        break;
                    }
                    if (node.lp.?.status != .optimal) break;
                    const tightened_bound = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                    node.lower_bound = @max(node.lower_bound, tightened_bound);
                    if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) break;
                }
            }
            if (node.lp.?.status == .infeasible) {
                if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
                continue;
            }
        }

        // Opt-in bounded subtree node exact 2-row aggregated MIR cuts (depth in 1..exact_aggr_cuts_node_max_depth),
        // verified directly on the ORIGINAL unrelaxed MILP so every admitted cut is globally valid.
        if (o.exact_aggr_cuts and node.depth > 0 and node.depth <= o.exact_aggr_cuts_node_max_depth and o.exact_aggr_cuts_node_max_rounds > 0 and node.lp.?.status == .optimal) {
            if (!closesGap(node.lower_bound, incumbent.*, o.tolerance) and !isIntegral(&node.m, &node.lp.?)) {
                for (0..o.exact_aggr_cuts_node_max_rounds) |_| {
                    if (node.lp.?.status != .optimal or isIntegral(&node.m, &node.lp.?)) break;
                    if (nodes.* >= o.max_nodes) {
                        aggr_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    if (stageBudgetExceeded(o.exact_aggr_cuts_options, bstate.aggr_cuts_start)) {
                        aggr_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    const remaining = o.exact_aggr_cuts_options.max_total_cuts -| aggr_cuts_stats.admitted;
                    const limit = @min(o.exact_aggr_cuts_options.max_cuts_per_round, remaining);
                    if (limit == 0) {
                        aggr_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    aggr_cuts_stats.rounds += 1;
                    aggr_cuts_stats.node_rounds += 1;
                    const added = try exact_aggr_cuts.separateVerifiedOnOriginal(&node.m, original, &node.lp.?, limit, o.exact_aggr_cuts_options, aggr_cuts_stats);
                    if (added == 0) break;
                    aggr_cuts_stats.node_admitted += added;
                    cuts.* += added;
                    const ndb: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
                    const fresh = try solveNodeRelaxation(&node.m, .{ .tolerance = node.relax_tolerance }, null, ndb, o.use_sparse_dual_reopt, true, dual_reopt_stats);
                    node.lp.?.deinit();
                    if (node.dual_basis) |*db| db.deinit();
                    node.lp = fresh.lp;
                    node.dual_basis = fresh.dual_basis;
                    nodes.* += 1;
                    if (node.lp.?.status == .infeasible) {
                        _ = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                        break;
                    }
                    if (node.lp.?.status != .optimal) break;
                    const tightened_bound = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                    node.lower_bound = @max(node.lower_bound, tightened_bound);
                    if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) break;
                }
            }
            if (node.lp.?.status == .infeasible) {
                if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
                continue;
            }
        }

        // Opt-in bounded subtree node exact `{0, 1/2}` Chvatal-Gomory cuts (depth in 1..exact_zero_half_cuts_node_max_depth),
        // verified directly on the ORIGINAL unrelaxed MILP so every admitted cut is globally valid.
        if (o.exact_zero_half_cuts and node.depth > 0 and node.depth <= o.exact_zero_half_cuts_node_max_depth and o.exact_zero_half_cuts_node_max_rounds > 0 and node.lp.?.status == .optimal) {
            if (!closesGap(node.lower_bound, incumbent.*, o.tolerance) and !isIntegral(&node.m, &node.lp.?)) {
                for (0..o.exact_zero_half_cuts_node_max_rounds) |_| {
                    if (node.lp.?.status != .optimal or isIntegral(&node.m, &node.lp.?)) break;
                    if (nodes.* >= o.max_nodes) {
                        zero_half_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    if (stageBudgetExceeded(o.exact_zero_half_cuts_options, bstate.zero_half_cuts_start)) {
                        zero_half_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    const remaining = o.exact_zero_half_cuts_options.max_total_cuts -| zero_half_cuts_stats.admitted;
                    const limit = @min(o.exact_zero_half_cuts_options.max_cuts_per_round, remaining);
                    if (limit == 0) {
                        zero_half_cuts_stats.stopped_budget += 1;
                        break;
                    }
                    zero_half_cuts_stats.rounds += 1;
                    zero_half_cuts_stats.node_rounds += 1;
                    const added = try exact_zero_half.separateVerifiedOnOriginal(&node.m, original, &node.lp.?, limit, o.exact_zero_half_cuts_options, zero_half_cuts_stats);
                    if (added == 0) break;
                    zero_half_cuts_stats.node_admitted += added;
                    cuts.* += added;
                    const ndb: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
                    const fresh = try solveNodeRelaxation(&node.m, .{ .tolerance = node.relax_tolerance }, null, ndb, o.use_sparse_dual_reopt, true, dual_reopt_stats);
                    node.lp.?.deinit();
                    if (node.dual_basis) |*db| db.deinit();
                    node.lp = fresh.lp;
                    node.dual_basis = fresh.dual_basis;
                    nodes.* += 1;
                    if (node.lp.?.status == .infeasible) {
                        _ = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                        break;
                    }
                    if (node.lp.?.status != .optimal) break;
                    const tightened_bound = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                    node.lower_bound = @max(node.lower_bound, tightened_bound);
                    if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) break;
                }
            }
            if (node.lp.?.status == .infeasible) {
                if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
                continue;
            }
        }

        // Opt-in bounded subtree node exact-GMI (depth in 1..exact_gmi_node_max_depth).
        // Cuts are appended ONLY to `node.m`, valid exclusively for this node's subtree
        // bounds, and NEVER leak to sibling or ancestor nodes or relax original source checks.
        if (o.exact_gmi and node.depth > 0 and node.depth <= o.exact_gmi_node_max_depth and o.exact_gmi_node_max_rounds > 0 and node.lp.?.status == .optimal) {
            if (!closesGap(node.lower_bound, incumbent.*, o.tolerance) and !isIntegral(&node.m, &node.lp.?)) {
                for (0..o.exact_gmi_node_max_rounds) |_| {
                    if (node.lp.?.status != .optimal or isIntegral(&node.m, &node.lp.?)) break;
                    if (nodes.* >= o.max_nodes) {
                        exact_stats.stopped_budget += 1;
                        break;
                    }
                    if (stageBudgetExceeded(o.exact_gmi_options, bstate.gmi_start)) {
                        exact_stats.stopped_budget += 1;
                        break;
                    }
                    const remaining = o.exact_gmi_options.max_total_cuts -| exact_stats.admitted;
                    const limit = @min(o.exact_gmi_options.max_cuts_per_round, remaining);
                    if (limit == 0) {
                        exact_stats.stopped_budget += 1;
                        break;
                    }
                    exact_stats.rounds += 1;
                    exact_stats.node_rounds += 1;
                    const added = try exact_gmi.separate(&node.m, &node.lp.?, limit, o.exact_gmi_options, exact_stats);
                    if (added == 0) break;
                    exact_stats.node_admitted += added;
                    cuts.* += added;
                    const ndb: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
                    const fresh = try solveNodeRelaxation(&node.m, .{ .tolerance = node.relax_tolerance }, null, ndb, o.use_sparse_dual_reopt, true, dual_reopt_stats);
                    node.lp.?.deinit();
                    if (node.dual_basis) |*db| db.deinit();
                    node.lp = fresh.lp;
                    node.dual_basis = fresh.dual_basis;
                    nodes.* += 1;
                    if (node.lp.?.status == .infeasible) {
                        _ = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                        break;
                    }
                    if (node.lp.?.status != .optimal) break;
                    const tightened_bound = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                    node.lower_bound = @max(node.lower_bound, tightened_bound);
                    if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) break;
                }
            }
            if (node.lp.?.status == .infeasible) {
                if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
                continue;
            }
        }

        var chosen = chooseBranchCandidate(&node, o, bstate);
        if (node.lp.?.status == .unbounded) {
            if (chosen == null) {
                if (!feasible(original, node.lp.?.x, 0, true) or !node.lp.?.verify(0)) return error.UnboundedIntegerRelaxationUnsupported;
                const ray = try node.lp.?.canonical.reconstruct(g, node.lp.?.proof.ray, true);
                defer g.free(ray);
                for (ray, original.variables.items) |r, v| if (v.kind != .continuous and r != @round(r)) return error.UnboundedIntegerRelaxationUnsupported;
                @memcpy(x, node.lp.?.x);
                incumbent.* = -model.inf;
                bound.* = -model.inf;
                status = .unbounded;
                break;
            }
            // A fractional unbounded LP base proves nothing about integer
            // feasibility: partition its integer variable before classifying.
        } else {
            if (node.lp.?.status != .optimal) return error.RelaxationLimit;
            if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) {
                bound.* = @min(bound.*, effectiveNodeBound(&node));
                continue;
            }
            const rounded = try g.dupe(f64, node.lp.?.x);
            defer g.free(rounded);
            for (rounded, original.variables.items) |*v, b| if (b.kind != .continuous) {
                v.* = @round(v.*);
            };
            _ = record(original, rounded, o.tolerance, x, incumbent);
            // Opt-in zero-tolerance exact-rational certified primal heuristics (`exact_primal_heuristic`).
            // At depth 0, runs before legacy pump/dive; if certified incumbent is found, skips redundant pump/dive.
            if (o.exact_primal_heuristic and node.depth <= o.exact_heuristic_max_depth and chosen != null) {
                var heur_budget_ok = true;
                if (stageBudgetExceeded(o.exact_heuristic_options, bstate.heuristic_start)) {
                    heuristic_stats.stopped_budget += 1;
                    heur_budget_ok = false;
                }
                if (heur_budget_ok) {
                    const inc_slice: ?[]const f64 = if (incumbent.* < model.inf) x else null;
                    var h_opts = o.exact_heuristic_options;
                    if (node.depth > 0 and inc_slice != null) {
                        h_opts.repair_diving = false;
                        h_opts.local_branching = false;
                        h_opts.max_polish_flips = @min(h_opts.max_polish_flips, 3);
                        h_opts.rins_max_nodes = @min(h_opts.rins_max_nodes, 10);
                    }
                    if (exact_heuristic.search(g, original, &node.m, &node.lp.?, inc_slice, h_opts, heuristic_stats)) |maybe_proof| {
                        if (maybe_proof) |proof_const| {
                            var proof = proof_const;
                            defer proof.deinit();
                            if (try proof.verify(original)) {
                                if (record(original, proof.x, 0, x, incumbent)) {
                                    heuristic_stats.admitted += 1;
                                }
                            }
                        }
                    } else |err| {
                        if (err == error.OutOfMemory or err == error.SourceMutated) return err;
                    }
                }
            }
            if (node.depth == 0 and incumbent.* == model.inf) {
                try pump(&node, original, o, x, incumbent);
                try dive(&node, original, o, x, incumbent, dual_reopt_stats);
                // If `exact_rins_dins` is enabled without `exact_primal_heuristic` and root still lacks an incumbent,
                // run one lightweight exact repair dive to seed an initial certified incumbent for RINS/DINS!
                if (o.exact_rins_dins and incumbent.* == model.inf) {
                    const seed_opts = exact_heuristic.Options{
                        .lock_rounding = true,
                        .repair_diving = true,
                        .rins = false,
                        .local_branching = false,
                        .max_dive_steps = 20,
                    };
                    if (exact_heuristic.search(g, original, &node.m, &node.lp.?, null, seed_opts, null)) |maybe_seed| {
                        if (maybe_seed) |seed_const| {
                            var sp = seed_const;
                            defer sp.deinit();
                            if (try sp.verify(original)) _ = record(original, sp.x, 0, x, incumbent);
                        }
                    } else |err| {
                        if (err == error.OutOfMemory) return err;
                    }
                }
            }
            // Opt-in zero-tolerance exact-rational RINS / DINS / Local-Branching / Guided-Diving LNS (`exact_rins_dins`).
            if (o.exact_rins_dins and incumbent.* < model.inf and chosen != null and !closesGap(node.lower_bound, incumbent.*, o.tolerance)) {
                const freq_ok = node.depth == 0 or
                    (node.depth <= o.exact_rins_dins_max_depth and
                        (o.exact_rins_dins_frequency <= 1 or node.serial % o.exact_rins_dins_frequency == 0));
                if (freq_ok and nodes.* < o.max_nodes) {
                    var lns_budget_ok = true;
                    if (stageBudgetExceeded(o.exact_lns_options, bstate.lns_start)) {
                        lns_stats.stopped_budget += 1;
                        lns_budget_ok = false;
                    }
                    if (lns_budget_ok) {
                        var lns_opts = o.exact_lns_options;
                        if (node.depth > 0) {
                            lns_opts.rins_max_nodes = @min(lns_opts.rins_max_nodes, 18);
                            lns_opts.dins_max_nodes = @min(lns_opts.dins_max_nodes, 18);
                            lns_opts.local_branching = false;
                            lns_opts.guided_diving = false;
                        }
                        if (exact_lns.search(g, original, &node.m, &node.lp.?, x, root_lp_x, lns_opts, lns_stats)) |maybe_lns| {
                            if (maybe_lns) |lns_const| {
                                var lns_res = lns_const;
                                defer lns_res.deinit();
                                if (try lns_res.verify(original)) {
                                    if (record(original, lns_res.proof.x, 0, x, incumbent)) {
                                        lns_stats.admitted += 1;
                                    }
                                }
                            }
                        } else |err| {
                            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
                        }
                    }
                }
            }
            if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) {
                bound.* = @min(bound.*, effectiveNodeBound(&node));
                continue;
            }

            // Opt-in checked exact-rational reduced-cost variable fixing (`exact_rc_fix`).
            if (o.exact_rc_fix and node.depth <= o.exact_rc_fix_max_depth and incumbent.* < model.inf and chosen != null and nodes.* < o.max_nodes) {
                var rc_budget_ok = true;
                if (stageBudgetExceeded(o.exact_rc_fix_options, bstate.rc_fix_start)) {
                    rc_fix_stats.stopped_budget += 1;
                    rc_budget_ok = false;
                }
                if (rc_budget_ok) {
                    if (exact_rc_fix.deriveSubtreeFromLp(g, &node.m, rc_base, &node.lp.?, x, o.exact_rc_fix_options, rc_fix_stats, dual_stats)) |*rc_const| {
                        var rc_proof = rc_const.*;
                        defer rc_proof.deinit();
                        if (rc_proof.status == .cutoff) {
                            node.rc_cutoff_cap = @min(node.rc_cutoff_cap, rc_proof.incumbent_lower_bound);
                            bound.* = @min(bound.*, node.rc_cutoff_cap);
                            continue;
                        } else if (rc_proof.status == .tightened) {
                            node.rc_cutoff_cap = @min(node.rc_cutoff_cap, rc_proof.incumbent_lower_bound);
                            for (node.m.variables.items, rc_proof.tightened_lower, rc_proof.tightened_upper) |*v, tlo, thi| {
                                v.lower = tlo;
                                v.upper = thi;
                            }
                            const basis = if (node.lp.?.proof.basis) |*b| b else null;
                            const ndb: ?*const dual_simplex.BoundedBasis = if (node.dual_basis) |*db| db else null;
                            const fresh = try solveNodeRelaxation(&node.m, .{ .tolerance = node.relax_tolerance }, basis, ndb, o.use_sparse_dual_reopt, true, dual_reopt_stats);
                            node.lp.?.deinit();
                            if (node.dual_basis) |*db| db.deinit();
                            node.lp = fresh.lp;
                            node.dual_basis = fresh.dual_basis;
                            nodes.* += 1;
                            if (node.lp.?.status == .infeasible) {
                                _ = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                                bound.* = @min(bound.*, node.rc_cutoff_cap);
                                continue;
                            }
                            if (node.lp.?.status != .optimal) return error.RelaxationLimit;
                            const tightened_lb = try relaxationBoundForNode(&node.m, &node.lp.?, o, dual_stats);
                            node.lower_bound = @max(node.lower_bound, tightened_lb);
                            for (rounded, node.lp.?.x, original.variables.items) |*dst, xv, b| {
                                dst.* = if (b.kind != .continuous) @round(xv) else xv;
                            }
                            _ = record(original, rounded, o.tolerance, x, incumbent);
                            if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) {
                                bound.* = @min(bound.*, effectiveNodeBound(&node));
                                continue;
                            }
                            chosen = chooseBranchCandidate(&node, o, bstate);
                        }
                    } else |err| {
                        if (err == error.OutOfMemory or err == error.SourceMutated) return err;
                    }
                }
            }

            if (chosen == null) {
                var fixed = try node.m.clone(g);
                defer fixed.deinit();
                for (fixed.variables.items, rounded) |*v, t| if (v.kind != .continuous) {
                    v.lower = t;
                    v.upper = t;
                };
                var repaired = try solveRelaxation(&fixed, .{ .tolerance = node.relax_tolerance }, null);
                defer repaired.deinit();
                var recorded = repaired.status == .optimal and record(original, repaired.x, o.tolerance, x, incumbent);
                // Keep exact-disabled behavior byte-for-byte unchanged. This is
                // an opt-in incumbent heuristic, not a weaker numerical gate.
                if (!recorded and (o.exact_gmi or o.exact_presolve or o.exact_probe or o.exact_coeff_tighten or o.exact_primal_heuristic or o.exact_rins_dins or o.exact_conflict_clique or o.exact_implied_bounds or o.exact_cover or o.exact_mir or o.exact_aggr_cuts or o.exact_zero_half_cuts or o.exact_rc_fix or o.use_sparse_dual_reopt or o.use_barrier_crossover_root) and repaired.status == .optimal)
                    recorded = try recordContinuousNeighbors(original, repaired.x, x, incumbent);
                if (!recorded and o.exact_dual_bound and allIntegersFixed(&node.m, rounded)) {
                    if (repaired.status == .infeasible) {
                        if (rational_dual.certifyInfeasibleLp(g, &node.m, &repaired, o.exact_dual_options, dual_stats)) |*f_const| {
                            var f = f_const.*;
                            defer f.deinit();
                            if (try f.verify(&node.m)) {
                                if (node.rc_cutoff_cap != model.inf) bound.* = @min(bound.*, node.rc_cutoff_cap);
                                continue;
                            }
                        } else |err| {
                            if (err == error.OutOfMemory) return err;
                        }
                    } else if (repaired.status == .optimal) {
                        if (rational_dual.certifyLp(g, &node.m, &repaired, o.exact_dual_options, dual_stats)) |*exact_const| {
                            var exact = exact_const.*;
                            defer exact.deinit();
                            if (try exact.verify(&node.m)) {
                                node.lower_bound = @max(node.lower_bound, exact.lower_bound);
                                if (closesGap(node.lower_bound, incumbent.*, o.tolerance)) {
                                    bound.* = @min(bound.*, effectiveNodeBound(&node));
                                    continue;
                                }
                            }
                        } else |err| {
                            if (err == error.OutOfMemory) return err;
                        }
                    }
                }
                if (!recorded) return error.IntegralRelaxationNumericalFailure;
                if (!closesGap(node.lower_bound, incumbent.*, o.tolerance) and o.exact_dual_bound and allIntegersFixed(&node.m, rounded) and repaired.status == .optimal) {
                    if (rational_dual.certifyLp(g, &node.m, &repaired, o.exact_dual_options, dual_stats)) |*exact_const| {
                        var exact = exact_const.*;
                        defer exact.deinit();
                        if (try exact.verify(&node.m)) node.lower_bound = @max(node.lower_bound, exact.lower_bound);
                    } else |err| {
                        if (err == error.OutOfMemory) return err;
                    }
                }
                // Never close an integral-looking node using a merely tolerant
                // LP objective. Its rigorous lower bound must close the gap.
                if (!closesGap(node.lower_bound, incumbent.*, o.tolerance)) return error.UncertifiedRelaxationBound;
                bound.* = @min(bound.*, effectiveNodeBound(&node));
                continue;
            }
        }
        if (nodes.* >= o.max_nodes or o.max_nodes - nodes.* < 2) {
            status = .node_limit;
            bound.* = @min(bound.*, effectiveNodeBound(&node));
            break;
        }
        var pair = try children(&node, chosen.?, o, serial.*, dual_stats, dual_reopt_stats, conflict_graph, conflict_stats, implied_table, implied_stats);
        var owned = true;
        defer if (owned) for (&pair) |*n| n.deinit();
        nodes.* += 2;
        serial.* += 2;
        const parent_obj = node.lower_bound;
        switch (o.branching) {
            .most_fractional => {
                var bestscore: f64 = -1;
                var candidates: usize = 0;
                for (node.lp.?.x, node.m.variables.items, 0..) |v, b, j| {
                    const distance = @abs(v - @round(v));
                    if (b.kind == .continuous or distance == 0 or @floor(v) < b.lower or @ceil(v) > b.upper or bstate.observations[j] >= o.reliability or candidates >= o.strong_candidates) continue;
                    const same = j == chosen.?;
                    if (!same and (nodes.* >= o.max_nodes or o.max_nodes - nodes.* < 2)) break;
                    candidates += 1;
                    var trial: [2]Node = undefined;
                    if (!same) {
                        trial = try children(&node, j, o, serial.*, dual_stats, dual_reopt_stats, conflict_graph, conflict_stats, implied_table, implied_stats);
                        nodes.* += 2;
                        serial.* += 2;
                    }
                    const tested = if (same) &pair else &trial;
                    var gain: f64 = 1e30;
                    for (tested) |n| {
                        const improvement = if (n.lp == null or n.lp.?.status == .infeasible) @as(f64, 1e20) else if (std.math.isFinite(n.lower_bound) and std.math.isFinite(parent_obj)) @max(0, n.lower_bound - parent_obj) else 0;
                        gain = @min(gain, improvement);
                    }
                    bstate.observations[j] += 1;
                    const update = @min(1e30, gain / distance);
                    bstate.costs[j] = (bstate.costs[j] * @as(f64, @floatFromInt(bstate.observations[j] - 1)) + update) / @as(f64, @floatFromInt(bstate.observations[j]));
                    if (gain > bestscore) {
                        bestscore = gain;
                        if (!same) {
                            for (&pair) |*n| n.deinit();
                            pair = trial;
                            chosen = j;
                        }
                    } else if (!same) for (&trial) |*n| n.deinit();
                }
            },
            .pseudocost => {
                _ = bstate.observePair(chosen.?, node.lp.?.x[chosen.?], parent_obj, &pair);
            },
            .reliability => {
                const chosen_initial = chosen.?;
                const chosen_was_unreliable = @min(bstate.down_obs[chosen_initial], bstate.up_obs[chosen_initial]) < o.reliability;
                const avg_d_pre = bstate.avgDown();
                const avg_u_pre = bstate.avgUp();
                const initial_actual_score = bstate.observePair(chosen_initial, node.lp.?.x[chosen_initial], parent_obj, &pair);
                // Compare strong-branching probes on an apples-to-apples pseudocost product scale:
                // if `chosen_initial` was already reliable (`min_obs >= o.reliability`), compare any
                // newly probed unreliable candidates against `chosen_initial`'s actual child gain product
                // as well so `pair` always retains the strongest evaluated split.
                var bestscore = initial_actual_score;
                if (o.reliability > 0 and o.strong_candidates > 0) {
                    var probes: usize = if (chosen_was_unreliable) 1 else 0;
                    if (probes < o.strong_candidates) {
                        const tried = try g.alloc(bool, node.lp.?.x.len);
                        defer g.free(tried);
                        @memset(tried, false);
                        tried[chosen_initial] = true;
                        while (probes < o.strong_candidates) {
                            if (nodes.* >= o.max_nodes or o.max_nodes - nodes.* < 2) break;
                            var next_j: ?usize = null;
                            var next_est: f64 = -1;
                            for (node.lp.?.x, node.m.variables.items, 0..) |v, b, j| {
                                if (tried[j] or b.kind == .continuous or v == @round(v) or @floor(v) < b.lower or @ceil(v) > b.upper) continue;
                                // Pre-observation check: probe any candidate whose directional observation
                                // count before probing at this node is `< o.reliability`.
                                if (@min(bstate.down_obs[j], bstate.up_obs[j]) >= o.reliability) continue;
                                const est = bstate.candidateScore(j, v, avg_d_pre, avg_u_pre);
                                if (est > next_est) {
                                    next_est = est;
                                    next_j = j;
                                }
                            }
                            const j = next_j orelse break;
                            tried[j] = true;
                            probes += 1;
                            var trial = try children(&node, j, o, serial.*, dual_stats, dual_reopt_stats, conflict_graph, conflict_stats, implied_table, implied_stats);
                            nodes.* += 2;
                            serial.* += 2;
                            const prod_score = bstate.observePair(j, node.lp.?.x[j], parent_obj, &trial);
                            if (prod_score > bestscore) {
                                bestscore = prod_score;
                                for (&pair) |*n| n.deinit();
                                pair = trial;
                                chosen = j;
                            } else {
                                for (&trial) |*n| n.deinit();
                            }
                        }
                    }
                }
            },
        }
        try queue.ensureUnusedCapacity(g, 2);
        for (pair) |n| queue.appendAssumeCapacity(n);
        owned = false;
    }
    if (status == .optimal and incumbent.* == model.inf) status = .infeasible;
    if (status == .optimal) bound.* = @min(bound.*, incumbent.*);
    if (status == .node_limit) {
        bound.* = @min(bound.*, incumbent.*);
        for (queue.items) |n| bound.* = @min(bound.*, effectiveNodeBound(&n));
    }
    return .{ .allocator = g, .status = status, .x = x, .objective = incumbent.*, .best_bound = bound.*, .nodes = nodes.*, .cuts = cuts.* };
}
/// General cyclic e-graph extraction: active eclasses, exactly one selected enode,
/// child closure, and big-M topological levels prohibit every selected cycle.
pub const DagExtractionMilp = struct {
    pub const Enode = struct { eclass: usize, children: []const usize, cost: f64 };
    pub fn encode(g: Allocator, classes: usize, nodes: []const Enode, root: usize) !model.Model {
        if (root >= classes) return error.InvalidGraph;
        var m = model.Model.init(g);
        errdefer m.deinit();
        for (nodes) |n| {
            if (n.eclass >= classes or n.cost < 0 or !std.math.isFinite(n.cost)) return error.InvalidGraph;
            _ = try m.addBinary(n.cost);
        }
        const active = m.variables.items.len;
        for (0..classes) |_| {
            _ = try m.addBinary(0);
        }
        const levels = m.variables.items.len;
        for (0..classes) |_| {
            _ = try m.addVar(0, @floatFromInt(classes), 0);
        }
        m.variables.items[active + root].lower = 1;
        var terms: std.ArrayList(model.Term) = .empty;
        defer terms.deinit(g);
        for (0..classes) |c| {
            terms.clearRetainingCapacity();
            try terms.append(g, .{ .variable = active + c, .coefficient = -1 });
            for (nodes, 0..) |n, j| if (n.eclass == c) {
                try terms.append(g, .{ .variable = j, .coefficient = 1 });
            };
            _ = try m.addConstraint(terms.items, 0, 0);
        }
        const big: @TypeOf(@as(f64, 0)) = @floatFromInt(classes + 1);
        for (nodes, 0..) |n, j| for (n.children) |child| {
            if (child >= classes) return error.InvalidGraph;
            _ = try m.addConstraint(&.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = active + child, .coefficient = -1 } }, -model.inf, 0);
            _ = try m.addConstraint(&.{ .{ .variable = levels + n.eclass, .coefficient = 1 }, .{ .variable = levels + child, .coefficient = -1 }, .{ .variable = j, .coefficient = -big } }, 1 - big, model.inf);
        };
        return m;
    }
    pub fn solve(g: Allocator, classes: usize, nodes: []const Enode, root: usize, o: Options) !Solution {
        var m = try encode(g, classes, nodes, root);
        defer m.deinit();
        return m.solveMilp(o);
    }
};

fn neighborOomCase(a: Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, 0, 0);
    _ = try m.addVar(0.25, 1, 1);
    var best: [2]f64 = .{ 0, 0 };
    var incumbent = model.inf;
    const near = [_]f64{ 0, std.math.nextAfter(f64, 0.25, 0) };
    try std.testing.expect(!feasible(&m, &near, 0, true));
    try std.testing.expect(try recordContinuousNeighbors(&m, &near, &best, &incumbent));
    try std.testing.expectEqual(@as(f64, 0.25), best[1]);
    try std.testing.expectEqual(@as(f64, 0.25), incumbent);
    try std.testing.expect(feasible(&m, &best, 0, true));
}
test "bounded continuous-neighbor incumbent search exhaustive OOM" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, neighborOomCase, .{});
}
test "bounded continuous-neighbor search never relaxes equality integer or dimensional limits" {
    const a = std.testing.allocator;
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, 1, 0);
    _ = try m.addVar(0, 1, 1);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 3 }}, 1, 1);
    var out: [2]f64 = .{ 0, 0 };
    var incumbent = model.inf;
    try std.testing.expect(!try recordContinuousNeighbors(&m, &.{ 0, 1.0 / 3.0 }, &out, &incumbent));
    try std.testing.expect(!try recordContinuousNeighbors(&m, &.{ 0.25, 1.0 / 3.0 }, &out, &incumbent));
    try std.testing.expect(!try recordContinuousNeighbors(&m, &.{ 0, model.inf }, &out, &incumbent));
    try std.testing.expectEqual(model.inf, incumbent);
    for (0..8) |_| _ = try m.addVar(0, 1, 0);
    const too_many = [_]f64{0} ** 10;
    var large_out = too_many;
    try std.testing.expect(!try recordContinuousNeighbors(&m, &too_many, &large_out, &incumbent));
}

test "ClockGuard v2 all eight MILP elapsed helpers saturate positive signed overflow" {
    const C = struct {
        fn now(_: *anyopaque) i128 {
            return std.math.maxInt(i128);
        }
    };
    var context: u8 = 0;
    const start = std.math.minInt(i128);
    const max = std.math.maxInt(u64);
    try std.testing.expectEqual(max, gmiElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, coverElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, mirElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, aggrCutsElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, zeroHalfCutsElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, rcFixElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, heuristicElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
    try std.testing.expectEqual(max, lnsElapsed(.{ .clock = .{ .context = &context, .now = C.now } }, start));
}

test "ClockGuard v2 nested source rejection propagates to distinct sibling observers even if original matches" {
    var m = model.Model.init(std.testing.allocator);
    defer m.deinit();
    var source = SolveClockGuard{ .original = &m, .snapshot = &m };
    const C = struct {
        fn now(ctx: *anyopaque) i128 {
            const ticks: *usize = @ptrCast(@alignCast(ctx));
            ticks.* += 1;
            return @intCast(ticks.*);
        }
    };
    var ticks = [_]usize{ 0, 0 };
    var slots: [2]SolveClockSlot = undefined;
    for (&slots, &ticks) |*slot, *counter| {
        slot.clock = .{ .context = counter, .now = C.now };
        slot.observer = .{};
        slot.wrapped = .{
            .inner = slot.clock,
            .observer = &slot.observer,
            .validation_context = &source,
            .validate = SolveClockGuard.validate,
        };
    }
    source.observers = &slots;
    slots[0].observer.rejectSource(); // E.g. nested separator's borrowed LP mutation.
    _ = GuardedClock.now(&slots[1].wrapped);
    try std.testing.expect(source.mutated and slots[1].observer.mutated);
    try std.testing.expectEqual(@as(usize, 0), ticks[0] + ticks[1]);
}
