//! Zero-tolerance exact-rational certified Large Neighborhood Search (RINS / DINS /
//! Local-Branching / Guided Diving) for MILP (`extremum.exact_lns`, v0.2.0).
//!
//! Complements `extremum.exact_heuristic` (v0.1.8) with richer, multi-neighborhood
//! sub-MILP primal improvement search when an incumbent `incumbent_x` and an LP
//! relaxation `lp` (plus optional root LP `root_lp_x` for DINS) are available:
//! - **RINS (`.rins`)**: Relaxation Induced Neighborhood Search (Danna, Rothberg,
//!   Le Pape): fixes integer/binary variables where `incumbent_x[j]` agrees with
//!   `lp.x[j]`, selects up to `rins_max_free_vars` highest-priority free integers
//!   (fixing remaining integers to `incumbent_x` so LARGE models with `n > 12` are
//!   handled cleanly!), adds an objective improvement cutoff, and solves a bounded
//!   deterministic single-threaded sub-MILP.
//! - **DINS (`.dins`)**: Distance Induced Neighborhood Search (Ghosh): uses distance
//!   between `incumbent_x`, node `lp.x`, and optional `root_lp_x` (fixing agreeing
//!   integers and imposing an `L1 <= dins_radius` neighborhood over uncertain binaries).
//! - **Local-Branching (`.local_branching`)**: Fischetti-Lodi asymmetric/symmetric
//!   Hamming-ball sub-MILP (`sum_{j in B_1} (1 - x_j) + sum_{j in B_0} x_j <= k`)
//!   over up to `local_branching_max_vars` active binaries (while fixing remaining
//!   integers to `incumbent_x` for large-model scalability).
//! - **Guided Diving (`.guided_diving`)**: Incumbent-guided fractional diving fixing
//!   variables toward `incumbent_x` when close and toward lock-preferred rounding
//!   when disagreed, solving warm LPs + compact continuous residual repair.
//!
//! **ZERO-TOLERANCE ADMISSION INVARIANT**:
//! Every candidate vector produced by any sub-MILP or diving pass is admitted ONLY
//! after passing `exact_heuristic.certifyPrimalPoint` (`PrimalProof.verify` against
//! the authoritative unpresolved `original_model` in BOTH `certificate.Sum` AND
//! checked `i128`/`i256` `Rational` arithmetic with ZERO tolerance!).
//! Enforces upfront finite `lp.x` / `incumbent_x` / `root_lp_x` validation,
//! pre/post-callback `Clock.now` immutability (`error.SourceMutated`), guarded
//! `errdefer` ownership transfers, and `1T == 4T` determinism.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const eh = @import("exact_heuristic.zig");
const milp = @import("milp.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;
pub const Clock = eh.Clock;
pub const PrimalProof = eh.PrimalProof;

pub const Neighborhood = enum {
    rins,
    dins,
    local_branching,
    guided_diving,
};

pub const Options = struct {
    rins: bool = true,
    dins: bool = true,
    local_branching: bool = true,
    guided_diving: bool = true,
    /// RINS free-variable selection cap. Excess disagreements are fixed to the
    /// incumbent only when it lies inside the node bounds; otherwise they remain free.
    rins_max_free_vars: usize = 16,
    rins_max_nodes: usize = 32,
    rins_agreement_tol: f64 = 1e-5,
    /// DINS free-variable selection cap (out-of-node incumbent values are never fixed).
    dins_max_free_vars: usize = 18,
    dins_max_nodes: usize = 32,
    dins_radius: usize = 5,
    /// Hamming radius `k` and variable cap for Fischetti-Lodi local branching.
    local_branching_k: usize = 4,
    local_branching_max_vars: usize = 20,
    local_branching_max_nodes: usize = 28,
    /// Maximum fixing steps and opposite-bound backtracks in guided diving.
    max_dive_steps: usize = 20,
    max_dive_backtracks: usize = 4,
    lp_tolerance: f64 = 1e-9,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    calls: usize = 0,
    submips_solved: usize = 0,
    candidates_tested: usize = 0,
    certified: usize = 0,
    admitted: usize = 0,
    rins_hits: usize = 0,
    dins_hits: usize = 0,
    local_branching_hits: usize = 0,
    guided_diving_hits: usize = 0,
    rejected_infeasible: usize = 0,
    rejected_source: usize = 0,
    skipped_numerical: usize = 0,
    stopped_budget: usize = 0,
    search_ns: u64 = 0,
    verify_ns: u64 = 0,
};

pub const Result = struct {
    proof: PrimalProof,
    neighborhood: Neighborhood,

    pub fn deinit(r: *Result) void {
        r.proof.deinit();
        r.* = undefined;
    }

    pub fn matches(r: *const Result, m: *const model.Model) bool {
        return r.proof.matches(m);
    }

    pub fn verify(r: *const Result, m: *const model.Model) !bool {
        return r.proof.verify(m);
    }
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

fn upstreamLatch(maybe_clock: ?Clock) ?*clock_guard.ObserverLatch {
    const c = maybe_clock orelse return null;
    if (c.now == ClockGuard.now) {
        const guard: *ClockGuard = @ptrCast(@alignCast(c.context));
        const inner = guard.clock orelse return null;
        return GuardedClock.upstream(inner);
    }
    return GuardedClock.upstream(c);
}

fn budgetExceeded(o: Options, start: i128) bool {
    const c = o.clock orelse return false;
    return GuardedClock.budgetExceededWithUpstream(c, o.max_time_ns, start, upstreamLatch(o.clock));
}

fn rationalLess(a: R, b: R) bool {
    const lhs: i256 = @as(i256, a.num) * @as(i256, b.den);
    const rhs: i256 = @as(i256, b.num) * @as(i256, a.den);
    return lhs < rhs;
}

fn sameF64Slice(a: []const f64, b: []const f64) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (@as(u64, @bitCast(u)) != @as(u64, @bitCast(v))) return false;
    }
    return true;
}

fn sameModelExact(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        a.quadratic.items.len != b.quadratic.items.len or
        a.cones.items.len != b.cones.items.len or
        @as(u64, @bitCast(a.objective_offset)) != @as(u64, @bitCast(b.objective_offset)) or
        a.objective_sense != b.objective_sense)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |x, y| {
        if (@as(u64, @bitCast(x.lower)) != @as(u64, @bitCast(y.lower)) or
            @as(u64, @bitCast(x.upper)) != @as(u64, @bitCast(y.upper)) or
            @as(u64, @bitCast(x.cost)) != @as(u64, @bitCast(y.cost)) or x.kind != y.kind) return false;
    }
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (@as(u64, @bitCast(x.lower)) != @as(u64, @bitCast(y.lower)) or
            @as(u64, @bitCast(x.upper)) != @as(u64, @bitCast(y.upper)) or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| {
            if (u.variable != v.variable or @as(u64, @bitCast(u.coefficient)) != @as(u64, @bitCast(v.coefficient))) return false;
        }
    }
    for (a.quadratic.items, b.quadratic.items) |x, y| {
        if (x.row != y.row or x.col != y.col or @as(u64, @bitCast(x.value)) != @as(u64, @bitCast(y.value))) return false;
    }
    for (a.cones.items, b.cones.items) |x, y| {
        if (x.normal != y.normal or x.tangent1 != y.tangent1 or x.tangent2 != y.tangent2 or
            @as(u64, @bitCast(x.mu)) != @as(u64, @bitCast(y.mu))) return false;
    }
    return true;
}

fn sameModel(a: *const model.Model, b: *const model.Model) bool {
    return a.quadratic.items.len == 0 and a.cones.items.len == 0 and sameModelExact(a, b);
}

const ClockGuard = struct {
    original_model: *const model.Model,
    orig_snap: *const model.Model,
    node_model: *const model.Model,
    node_snap: *const model.Model,
    lp: *const model.LpSolution,
    lp_status_snap: simplex.Status,
    lp_source_matched_pre: bool,
    x_lp_snap: []const f64,
    incumbent_x: []const f64,
    inc_snap: []const f64,
    root_lp_x: ?[]const f64,
    root_snap: ?[]const f64,
    clock: ?Clock,
    mutated: bool = false,

    fn sourcesMatch(guard: *const ClockGuard) bool {
        const root_unchanged = if (guard.root_snap) |rs|
            (if (guard.root_lp_x) |rx| sameF64Slice(rs, rx) else false)
        else
            (guard.root_lp_x == null);
        return sameModelExact(guard.orig_snap, guard.original_model) and
            sameModelExact(guard.node_snap, guard.node_model) and
            (!guard.lp_source_matched_pre or sameModelExact(guard.node_snap, &guard.lp.source)) and
            guard.lp.status == guard.lp_status_snap and
            sameF64Slice(guard.x_lp_snap, guard.lp.x) and
            sameF64Slice(guard.inc_snap, guard.incumbent_x) and
            root_unchanged;
    }

    fn check(guard: *ClockGuard) bool {
        if (GuardedClock.upstreamMutated(guard.clock)) guard.mutated = true;
        if (!guard.mutated and !guard.sourcesMatch()) guard.mutated = true;
        if (guard.mutated) {
            if (guard.clock) |c| {
                if (GuardedClock.upstream(c)) |parent| parent.rejectSource();
            }
        }
        return !guard.mutated;
    }

    fn now(context: *anyopaque) i128 {
        const guard: *@This() = @ptrCast(@alignCast(context));
        _ = guard.check();
        const t = if (guard.clock) |c| c.now(c.context) else 0;
        _ = guard.check();
        return t;
    }
};

fn compatibleModels(orig: *const model.Model, node: *const model.Model) bool {
    if (orig.variables.items.len != node.variables.items.len or
        orig.objective_offset != node.objective_offset or
        orig.objective_sense != node.objective_sense or
        orig.quadratic.items.len != 0 or node.quadratic.items.len != 0 or
        orig.cones.items.len != 0 or node.cones.items.len != 0)
    {
        return false;
    }
    for (orig.variables.items, node.variables.items) |ov, nv| {
        if (ov.cost != nv.cost or ov.kind != nv.kind) return false;
    }
    return true;
}

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.NonFinite;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost)) return error.NonFinite;
        if (std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == model.inf or v.upper == -model.inf) return error.InvalidBounds;
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf) return error.InvalidBounds;
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

fn allFinite(xs: []const f64) bool {
    for (xs) |v| if (!std.math.isFinite(v)) return false;
    return true;
}

fn ehOptionsNoClock(lp_tol: f64) eh.Options {
    return .{
        .lp_tolerance = lp_tol,
        .clock = null,
        .max_time_ns = null,
    };
}

const LnsTracker = struct {
    allocator: Allocator,
    guard: *ClockGuard,
    best_proof: ?PrimalProof = null,
    best_nbhd: Neighborhood = .rins,
    best_obj: R,
    cur_inc: []f64,

    fn deinit(t: *LnsTracker) void {
        if (t.best_proof) |*p| p.deinit();
        t.allocator.free(t.cur_inc);
        t.* = undefined;
    }

    /// Offers `cand` to zero-tolerance `eh.certifyPrimalPoint` on `orig_snap`.
    /// Accepts ONLY if exact certification passes AND `exact_objective < best_obj`.
    fn tryOffer(
        t: *LnsTracker,
        orig_snap: *const model.Model,
        cand: []const f64,
        nbhd: Neighborhood,
        options: Options,
        stats: ?*Stats,
    ) !bool {
        if (stats) |s| s.candidates_tested += 1;
        const v_start = stamp(options);
        var proof = eh.certifyPrimalPoint(t.allocator, orig_snap, cand, ehOptionsNoClock(options.lp_tolerance), null) catch |err| {
            if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (stats) |s| s.rejected_infeasible += 1;
            return false;
        };
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);

        if (!t.guard.check() or !rationalLess(proof.exact_objective, t.best_obj)) {
            proof.deinit();
            return false;
        }

        // Tag strategy for downstream diagnostic clarity while preserving exact verified fields.
        proof.strategy = switch (nbhd) {
            .rins, .dins => .rins_polish,
            .local_branching => .local_branching,
            .guided_diving => .repair_diving,
        };

        @memcpy(t.cur_inc, proof.x);
        t.best_obj = proof.exact_objective;
        if (t.best_proof) |*old| old.deinit();
        t.best_proof = proof;
        t.best_nbhd = nbhd;
        return true;
    }
};

const SubMipError = Allocator.Error;

fn addObjectiveCutoffRow(sub: *model.Model, best_obj: R) !void {
    const g = sub.allocator;
    const enc = best_obj.bounds() catch return;
    if (!std.math.isFinite(enc.upper)) return;
    // Normalized objective `c^T x + offset <= enc.upper` -> `c^T x <= enc.upper - offset + 1e-7` (safe numerical hint;
    // final strictness `exact_objective < best_obj` is enforced in exact `Rational`!).
    const rhs = enc.upper - sub.objective_offset;
    if (!std.math.isFinite(rhs)) return;
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    for (sub.variables.items, 0..) |v, j| {
        if (v.cost != 0) try terms.append(g, .{ .variable = j, .coefficient = v.cost });
    }
    if (terms.items.len > 0) {
        _ = sub.addConstraint(terms.items, -model.inf, rhs) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
        };
    }
}

fn solveSubMipAndOffer(
    sub: *const model.Model,
    max_nodes: usize,
    nbhd: Neighborhood,
    orig_snap: *const model.Model,
    options: Options,
    stats: ?*Stats,
    tracker: *LnsTracker,
) SubMipError!bool {
    if (max_nodes == 0) return false;
    if (stats) |s| s.submips_solved += 1;
    var sub_sol = milp.solve(sub, .{
        .max_nodes = max_nodes,
        .threads = 1,
        .cuts = false,
        .pump_iterations = 1,
        .branching = .pseudocost,
        .exact_presolve = false,
        .exact_probe = false,
        .exact_coeff_tighten = false,
        .exact_conflict_clique = false,
        .exact_implied_bounds = false,
        .exact_primal_heuristic = false,
        .exact_rins_dins = false,
        .exact_cover = false,
        .exact_mir = false,
        .exact_rc_fix = false,
        .exact_gmi = false,
        .exact_dual_bound = false,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (stats) |s| s.skipped_numerical += 1;
        return false;
    };
    defer sub_sol.deinit();

    if (sub_sol.status == .optimal or (sub_sol.status == .node_limit and sub_sol.objective < model.inf)) {
        const n = orig_snap.variables.items.len;
        if (sub_sol.x.len >= n) {
            return tracker.tryOffer(orig_snap, sub_sol.x[0..n], nbhd, options, stats);
        }
    }
    return false;
}

const RankedVar = struct { j: usize, score: f64 };

fn sortRankedDesc(items: []RankedVar) void {
    std.sort.pdq(RankedVar, items, {}, struct {
        fn less(_: void, a: RankedVar, b: RankedVar) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.j < b.j;
        }
    }.less);
}

/// 1. Deterministic RINS neighborhood sub-MILP (scales to arbitrary `n` by ranking
/// disagreeing integers and keeping up to `options.rins_max_free_vars` free).
fn runRins(
    g: Allocator,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    x_lp: []const f64,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *LnsTracker,
) SubMipError!bool {
    @setFloatMode(.strict);
    if (!options.rins or options.rins_max_free_vars == 0 or options.rins_max_nodes == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    const n = node_snap.variables.items.len;
    var disagree: std.ArrayList(RankedVar) = .empty;
    defer disagree.deinit(g);

    var n_agree: usize = 0;
    for (node_snap.variables.items, x_lp, tracker.cur_inc, 0..) |mv, xl, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        const diff = @abs(xl - xi);
        if (diff <= options.rins_agreement_tol and xi >= mv.lower and xi <= mv.upper) {
            n_agree += 1;
        } else {
            // Rank by LP-incumbent disagreement weighted by objective magnitude.
            const w = diff * (1.0 + 0.05 * @min(@abs(mv.cost), 100.0));
            try disagree.append(g, .{ .j = j, .score = w });
        }
    }

    if (disagree.items.len == 0) return false;
    sortRankedDesc(disagree.items);

    const keep_free = @min(disagree.items.len, options.rins_max_free_vars);
    // Require at least 1 integer variable fixed (either via agreement or cap) so sub-MIP is strictly smaller.
    if (n_agree == 0 and keep_free == disagree.items.len) return false;

    const is_free = try g.alloc(bool, n);
    defer g.free(is_free);
    @memset(is_free, false);
    for (disagree.items[0..keep_free]) |rv| is_free[rv.j] = true;

    var sub = node_snap.clone(g) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    defer sub.deinit();
    for (sub.variables.items, tracker.cur_inc, 0..) |*mv, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        if (!is_free[j] and xi >= mv.lower and xi <= mv.upper) {
            mv.lower = xi;
            mv.upper = xi;
        }
    }
    try addObjectiveCutoffRow(&sub, tracker.best_obj);
    return solveSubMipAndOffer(&sub, options.rins_max_nodes, .rins, orig_snap, options, stats, tracker);
}

/// 2. Deterministic DINS (Distance Induced Neighborhood Search, Ghosh):
/// fixes integers where `incumbent_x`, `lp.x`, and `root_lp_x` (when available) agree
/// (`|x_inc - x_lp| < 0.45` and `|x_inc - x_root| < 0.45`), and imposes a Hamming
/// radius `<= options.dins_radius` over free binaries.
fn runDins(
    g: Allocator,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    x_lp: []const f64,
    root_lp_x: ?[]const f64,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *LnsTracker,
) SubMipError!bool {
    @setFloatMode(.strict);
    if (!options.dins or options.dins_max_free_vars == 0 or options.dins_max_nodes == 0 or options.dins_radius == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    const n = node_snap.variables.items.len;
    var cands: std.ArrayList(RankedVar) = .empty;
    defer cands.deinit(g);

    var n_fixed: usize = 0;
    for (node_snap.variables.items, x_lp, tracker.cur_inc, 0..) |mv, xl, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        const d_node = @abs(xl - xi);
        const d_root = if (root_lp_x) |rx| @abs(rx[j] - xi) else d_node;
        // DINS core criterion: if both node LP and root LP round to `xi` (`< 0.45`), fix to `xi`!
        if (d_node < 0.45 and d_root < 0.45 and xi >= mv.lower and xi <= mv.upper) {
            n_fixed += 1;
        } else {
            const score = (d_node + d_root) * (1.0 + 0.05 * @min(@abs(mv.cost), 100.0));
            try cands.append(g, .{ .j = j, .score = score });
        }
    }

    if (cands.items.len == 0) return false;
    sortRankedDesc(cands.items);

    const keep_free = @min(cands.items.len, options.dins_max_free_vars);
    const is_free = try g.alloc(bool, n);
    defer g.free(is_free);
    @memset(is_free, false);
    for (cands.items[0..keep_free]) |rv| is_free[rv.j] = true;

    var sub = node_snap.clone(g) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    defer sub.deinit();

    var hamming_terms: std.ArrayList(model.Term) = .empty;
    defer hamming_terms.deinit(g);
    var ones_in_ball: i64 = 0;

    for (sub.variables.items, tracker.cur_inc, 0..) |*mv, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        if (!is_free[j] and xi >= mv.lower and xi <= mv.upper) {
            mv.lower = xi;
            mv.upper = xi;
        } else if (mv.kind == .binary or (mv.lower == 0.0 and mv.upper == 1.0)) {
            if (xi == 1.0) {
                try hamming_terms.append(g, .{ .variable = j, .coefficient = -1.0 });
                ones_in_ball += 1;
            } else if (xi == 0.0) {
                try hamming_terms.append(g, .{ .variable = j, .coefficient = 1.0 });
            }
        }
    }

    if (hamming_terms.items.len > options.dins_radius) {
        const rhs: f64 = @floatFromInt(@as(i64, @intCast(options.dins_radius)) - ones_in_ball);
        _ = sub.addConstraint(hamming_terms.items, -model.inf, rhs) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
        };
    } else if (n_fixed == 0 and keep_free == cands.items.len) {
        return false;
    }

    try addObjectiveCutoffRow(&sub, tracker.best_obj);
    return solveSubMipAndOffer(&sub, options.dins_max_nodes, .dins, orig_snap, options, stats, tracker);
}

/// 3. Deterministic Fischetti-Lodi Local-Branching neighborhood (`Hamming <= k`):
/// selects up to `local_branching_max_vars` binaries with highest potential objective/LP
/// improvement, fixes remaining integers to `incumbent_x` so large models remain fast,
/// and solves the bounded Hamming-ball sub-MILP.
fn runLocalBranching(
    g: Allocator,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    x_lp: []const f64,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *LnsTracker,
) SubMipError!bool {
    @setFloatMode(.strict);
    if (!options.local_branching or options.local_branching_k == 0 or options.local_branching_max_vars < 2 or options.local_branching_max_nodes == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    const n = node_snap.variables.items.len;
    var bin_cands: std.ArrayList(RankedVar) = .empty;
    defer bin_cands.deinit(g);

    for (node_snap.variables.items, x_lp, tracker.cur_inc, 0..) |mv, xl, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        const is_bin = mv.kind == .binary or (mv.lower >= 0.0 and mv.upper <= 1.0);
        if (!is_bin) continue;
        // Prefer binaries that can improve objective when flipped OR disagree with LP!
        const flip_delta = if (xi == 1.0) -mv.cost else mv.cost; // negative flip_delta = improves min objective!
        const gain_hint: f64 = if (flip_delta < 0) -flip_delta else 0.0;
        const score = @abs(xl - xi) * 10.0 + @min(gain_hint, 100.0);
        try bin_cands.append(g, .{ .j = j, .score = score });
    }

    if (bin_cands.items.len < 2) return false;
    sortRankedDesc(bin_cands.items);

    const k_vars = @min(bin_cands.items.len, options.local_branching_max_vars);
    const radius = @min(options.local_branching_k, k_vars - 1);
    if (radius == 0) return false;

    const in_ball = try g.alloc(bool, n);
    defer g.free(in_ball);
    @memset(in_ball, false);
    for (bin_cands.items[0..k_vars]) |rv| in_ball[rv.j] = true;

    var sub = node_snap.clone(g) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    defer sub.deinit();

    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    var ones: i64 = 0;

    for (sub.variables.items, tracker.cur_inc, 0..) |*mv, xi, j| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        if (in_ball[j]) {
            if (xi == 1.0) {
                try terms.append(g, .{ .variable = j, .coefficient = -1.0 });
                ones += 1;
            } else {
                try terms.append(g, .{ .variable = j, .coefficient = 1.0 });
            }
        } else if (xi >= mv.lower and xi <= mv.upper) {
            mv.lower = xi;
            mv.upper = xi;
        }
    }

    const rhs: f64 = @floatFromInt(@as(i64, @intCast(radius)) - ones);
    _ = sub.addConstraint(terms.items, -model.inf, rhs) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    try addObjectiveCutoffRow(&sub, tracker.best_obj);
    return solveSubMipAndOffer(&sub, options.local_branching_max_nodes, .local_branching, orig_snap, options, stats, tracker);
}

fn solveResidualContinuousAndOffer(
    g: Allocator,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    int_cand: []const f64,
    has_continuous: bool,
    options: Options,
    stats: ?*Stats,
    tracker: *LnsTracker,
) !bool {
    if (try tracker.tryOffer(orig_snap, int_cand, .guided_diving, options, stats)) return true;
    if (!has_continuous) return false;

    const n = orig_snap.variables.items.len;
    var cont_model = model.Model.init(g);
    defer cont_model.deinit();
    cont_model.objective_sense = orig_snap.objective_sense;

    const var_to_cont = try g.alloc(?usize, n);
    defer g.free(var_to_cont);
    @memset(var_to_cont, null);

    var cont_to_var: std.ArrayList(usize) = .empty;
    defer cont_to_var.deinit(g);

    for (orig_snap.variables.items, node_snap.variables.items, 0..) |ov, nv, j| {
        if (ov.kind == .continuous) {
            const lo = @max(ov.lower, nv.lower);
            const hi = @min(ov.upper, nv.upper);
            if (lo > hi) return false;
            const cid = try cont_model.addVar(lo, hi, ov.cost);
            var_to_cont[j] = cid;
            try cont_to_var.append(g, j);
        }
    }
    if (cont_to_var.items.len == 0) return false;

    var row_terms: std.ArrayList(model.Term) = .empty;
    defer row_terms.deinit(g);

    for (orig_snap.constraints.items) |r| {
        var int_act = cert.Sum{};
        row_terms.clearRetainingCapacity();
        for (r.terms) |t| {
            if (var_to_cont[t.variable]) |cid| {
                try row_terms.append(g, .{ .variable = cid, .coefficient = t.coefficient });
            } else {
                int_act.add(t.coefficient, int_cand[t.variable]);
            }
        }
        if (row_terms.items.len == 0) {
            if (std.math.isFinite(r.upper) and !int_act.le(r.upper, 0)) return false;
            var neg = int_act;
            neg.negative = !neg.negative;
            if (std.math.isFinite(r.lower) and !neg.le(-r.lower, 0)) return false;
            continue;
        }
        var lo_rhs: f64 = -model.inf;
        var hi_rhs: f64 = model.inf;
        if (std.math.isFinite(r.lower)) {
            var s = cert.Sum{};
            s.add(r.lower, 1);
            var sub = int_act;
            sub.negative = !sub.negative;
            s.merge(sub);
            lo_rhs = s.value() orelse return false;
        }
        if (std.math.isFinite(r.upper)) {
            var s = cert.Sum{};
            s.add(r.upper, 1);
            var sub = int_act;
            sub.negative = !sub.negative;
            s.merge(sub);
            hi_rhs = s.value() orelse return false;
        }
        if (lo_rhs > hi_rhs) return false;
        _ = try cont_model.addConstraint(row_terms.items, lo_rhs, hi_rhs);
    }

    const tol = if (std.math.isFinite(options.lp_tolerance) and options.lp_tolerance > 0) options.lp_tolerance else 1e-9;
    var res = cont_model.solveLp(.{ .algorithm = .revised, .tolerance = tol }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (stats) |s| s.skipped_numerical += 1;
        return false;
    };
    defer res.deinit();
    if (res.status != .optimal) return false;

    const full = try g.dupe(f64, int_cand);
    defer g.free(full);
    for (cont_to_var.items, res.x) |orig_j, xv| full[orig_j] = xv;
    return tracker.tryOffer(orig_snap, full, .guided_diving, options, stats);
}

/// 4. Incumbent-Guided Diving (Danna, Rothberg, Le Pape):
/// first diversifies a fractional integer, then fixes least-fractional variables
/// toward `incumbent_x` when within `0.85` (otherwise rounding), warm-reoptimizing
/// the LP with bounded opposite-fixing backtracks.
fn runGuidedDiving(
    g: Allocator,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    x_lp_init: []const f64,
    has_continuous: bool,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *LnsTracker,
) !bool {
    @setFloatMode(.strict);
    if (!options.guided_diving or options.max_dive_steps == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    var work = try node_snap.clone(g);
    defer work.deinit();

    var lp_owned: ?model.LpSolution = null;
    defer if (lp_owned) |*l| l.deinit();

    var cur_x: []const f64 = x_lp_init;
    var cur_basis: ?*const simplex.Basis = null;
    var backtracks: usize = 0;
    const tol = if (std.math.isFinite(options.lp_tolerance) and options.lp_tolerance > 0) options.lp_tolerance else 1e-9;
    const lp_opts = simplex.Options{ .algorithm = .revised, .tolerance = tol };

    // Diversify one variable away from the incumbent, then guide the remaining fixings.
    var improved = false;
    const cand_int = try g.dupe(f64, tracker.cur_inc);
    defer g.free(cand_int);

    var steps: usize = 0;
    while (steps < options.max_dive_steps) : (steps += 1) {
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        var best_j: ?usize = null;
        var best_score: f64 = model.inf;
        for (work.variables.items, cur_x, 0..) |mv, xv, j| {
            if (mv.kind == .continuous or mv.lower == mv.upper) continue;
            const frac = @abs(xv - @round(xv));
            if (frac <= 1e-7) continue;
            // On step 0, pick a fractional variable whose objective wants to flip away from incumbent!
            if (steps == 0) {
                const xi = tracker.cur_inc[j];
                const alt = if (xi <= mv.lower) @min(mv.upper, xi + 1.0) else @max(mv.lower, xi - 1.0);
                const obj_delta = mv.cost * (alt - xi);
                const s = obj_delta + frac;
                if (s < best_score) {
                    best_score = s;
                    best_j = j;
                }
            } else if (frac < best_score) {
                best_score = frac;
                best_j = j;
            }
        }

        const j = best_j orelse {
            for (cand_int, cur_x, work.variables.items) |*dst, xv, mv| {
                dst.* = if (mv.kind == .continuous) xv else @round(xv);
            }
            if (try solveResidualContinuousAndOffer(g, orig_snap, node_snap, cand_int, has_continuous, options, stats, tracker)) {
                improved = true;
            }
            break;
        };

        const mv = work.variables.items[j];
        const xv = cur_x[j];
        const xi = tracker.cur_inc[j];
        const target: f64 = if (steps == 0) blk: {
            // Flip step 0 variable away from incumbent toward LP direction to explore a new basin!
            if (xv > xi and @ceil(xv) <= mv.upper) break :blk @ceil(xv);
            if (xv < xi and @floor(xv) >= mv.lower) break :blk @floor(xv);
            break :blk if (mv.cost < 0) @min(mv.upper, @ceil(xv)) else @max(mv.lower, @floor(xv));
        } else blk: {
            // Guided step: follow incumbent `xi` if within `[floor(xv), ceil(xv)]` and bounds!
            if (xi >= mv.lower and xi <= mv.upper and @abs(xv - xi) <= 0.85) break :blk xi;
            break :blk @max(mv.lower, @min(mv.upper, @round(xv)));
        };

        const old_lo = work.variables.items[j].lower;
        const old_hi = work.variables.items[j].upper;
        work.variables.items[j].lower = target;
        work.variables.items[j].upper = target;

        var next_lp = work.solveLpWarm(lp_opts, cur_basis) catch |err| blk_lp: {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            var fb = lp_opts;
            fb.algorithm = .dictionary;
            break :blk_lp work.solveLp(fb) catch |err2| {
                if (err2 == error.OutOfMemory) return error.OutOfMemory;
                if (stats) |s| s.skipped_numerical += 1;
                return improved;
            };
        };

        if (next_lp.status == .infeasible and backtracks < options.max_dive_backtracks) {
            next_lp.deinit();
            backtracks += 1;
            const opp: f64 = if (target <= @floor(xv)) @min(old_hi, @ceil(xv)) else @max(old_lo, @floor(xv));
            if (opp == target or opp < old_lo or opp > old_hi) break;
            work.variables.items[j].lower = opp;
            work.variables.items[j].upper = opp;
            next_lp = work.solveLpWarm(lp_opts, cur_basis) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                break;
            };
        }

        if (next_lp.status != .optimal) {
            next_lp.deinit();
            break;
        }
        if (lp_owned) |*old| old.deinit();
        lp_owned = next_lp;
        cur_x = lp_owned.?.x;
        cur_basis = if (lp_owned.?.proof.basis) |*b| b else null;

        if (try tracker.tryOffer(orig_snap, cur_x, .guided_diving, options, stats)) {
            improved = true;
            break;
        }
    }
    return improved;
}

/// Run deterministic RINS / DINS / Local-Branching / Guided-Diving primal neighborhood
/// search around an existing `incumbent_x` and optimal `lp` (plus optional `root_lp_x`).
/// - Validates finite `lp.x`, `incumbent_x`, and `root_lp_x` upfront (`error.InvalidSourceLp`).
/// - Certifies `incumbent_x` upfront with zero tolerance (`error.InvalidCandidate` if infeasible).
/// - Admits a new point ONLY if `eh.certifyPrimalPoint` succeeds with zero tolerance on
///   `original_model` AND strictly improves `exact_objective`.
/// - Enforces pre/post-callback `Clock.now` immutability (`error.SourceMutated`).
pub fn search(
    g: Allocator,
    original_model: *const model.Model,
    node_model: *const model.Model,
    lp: *const model.LpSolution,
    incumbent_x: []const f64,
    root_lp_x: ?[]const f64,
    options: Options,
    stats: ?*Stats,
) !?Result {
    @setFloatMode(.strict);
    if (stats) |s| s.calls += 1;
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return null;
    }
    if (!std.math.isFinite(options.lp_tolerance) or options.lp_tolerance <= 0 or
        !std.math.isFinite(options.rins_agreement_tol) or options.rins_agreement_tol < 0)
    {
        return error.InvalidOptions;
    }

    var orig_snap = original_model.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer orig_snap.deinit();

    var node_snap = node_model.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer node_snap.deinit();

    const x_lp_snap = try g.dupe(f64, lp.x);
    defer g.free(x_lp_snap);

    const inc_snap = try g.dupe(f64, incumbent_x);
    defer g.free(inc_snap);

    const root_snap: ?[]f64 = if (root_lp_x) |rx| try g.dupe(f64, rx) else null;
    defer if (root_snap) |rs| g.free(rs);

    const lp_status_snap = lp.status;
    const lp_source_matched_pre = sameModel(&node_snap, &lp.source);

    var guard = ClockGuard{
        .original_model = original_model,
        .orig_snap = &orig_snap,
        .node_model = node_model,
        .node_snap = &node_snap,
        .lp = lp,
        .lp_status_snap = lp_status_snap,
        .lp_source_matched_pre = lp_source_matched_pre,
        .x_lp_snap = x_lp_snap,
        .incumbent_x = incumbent_x,
        .inc_snap = inc_snap,
        .root_lp_x = root_lp_x,
        .root_snap = root_snap,
        .clock = options.clock,
    };
    var guarded_options = options;
    if (options.clock != null) {
        guarded_options.clock = .{ .context = &guard, .now = ClockGuard.now };
    }

    var result = searchInternal(
        g,
        original_model,
        &orig_snap,
        &node_snap,
        lp_status_snap,
        lp_source_matched_pre,
        x_lp_snap,
        inc_snap,
        root_snap,
        guarded_options,
        &guard,
        stats,
    ) catch |err| {
        if (err == error.SourceMutated) return error.SourceMutated;
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return err;
    };
    errdefer if (result) |*r| r.deinit();
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    return result;
}

fn searchInternal(
    g: Allocator,
    original_model: *const model.Model,
    orig_snap: *const model.Model,
    node_snap: *const model.Model,
    lp_status_snap: simplex.Status,
    lp_source_matched_pre: bool,
    x_lp_snap: []const f64,
    inc_snap: []const f64,
    root_snap: ?[]const f64,
    options: Options,
    guard: *ClockGuard,
    stats: ?*Stats,
) !?Result {
    @setFloatMode(.strict);
    const start = stamp(options);

    validateLinearModel(orig_snap) catch |err| {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        if (!guard.check()) return error.SourceMutated;
        return err;
    };
    validateLinearModel(node_snap) catch |err| {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        if (!guard.check()) return error.SourceMutated;
        return err;
    };

    const n = orig_snap.variables.items.len;
    const root_ok_len = if (root_snap) |rs| (rs.len == n and allFinite(rs)) else true;
    if (!compatibleModels(orig_snap, node_snap) or
        lp_status_snap != .optimal or
        x_lp_snap.len != n or
        !lp_source_matched_pre or
        !allFinite(x_lp_snap) or
        inc_snap.len != n or
        !allFinite(inc_snap) or
        !root_ok_len)
    {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        if (!guard.check()) return error.SourceMutated;
        return error.InvalidSourceLp;
    }

    // Verify supplied `incumbent_x` with zero tolerance to establish exact baseline objective.
    var base_proof = eh.certifyPrimalPoint(g, orig_snap, inc_snap, ehOptionsNoClock(options.lp_tolerance), null) catch |err| {
        if (stats) |s| s.search_ns +|= elapsed(options, start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        if (stats) |s| {
            if (err != error.OutOfMemory) s.rejected_infeasible += 1;
        }
        return err;
    };
    const base_obj = base_proof.exact_objective;
    base_proof.deinit();

    const cur_inc_buf = try g.dupe(f64, inc_snap);
    var tracker = LnsTracker{
        .allocator = g,
        .guard = guard,
        .best_obj = base_obj,
        .cur_inc = cur_inc_buf,
    };
    defer tracker.deinit();

    var has_integer = false;
    var has_continuous = false;
    for (orig_snap.variables.items) |mv| {
        if (mv.kind == .continuous) has_continuous = true else has_integer = true;
    }

    if (n > 0 and has_integer) {
        // 1. RINS
        _ = try runRins(g, orig_snap, node_snap, x_lp_snap, options, start, stats, &tracker);

        // 2. DINS (runs when RINS didn't improve or when `root_lp_x` provides complementary info)
        if (tracker.best_proof == null or root_snap != null) {
            _ = try runDins(g, orig_snap, node_snap, x_lp_snap, root_snap, options, start, stats, &tracker);
        }

        // 3. Local-Branching polish
        _ = try runLocalBranching(g, orig_snap, node_snap, x_lp_snap, options, start, stats, &tracker);

        // 4. Incumbent-Guided Diving (runs if sub-MIPs haven't found an improvement yet)
        if (tracker.best_proof == null) {
            _ = try runGuidedDiving(g, orig_snap, node_snap, x_lp_snap, has_continuous, options, start, stats, &tracker);
        }
    }

    if (stats) |s| s.search_ns +|= elapsed(options, start);

    // Sticky per-observation + post-callback source-immutability check (ALWAYS runs, even when `best_proof == null`).
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (upstreamLatch(options.clock)) |parent| {
        parent.sync();
        if (parent.expired or parent.stopped) {
            if (stats) |s| s.stopped_budget += 1;
            return null;
        }
    }
    if (tracker.best_proof) |*winner_ptr| {
        const v_start = stamp(options);
        const ok = winner_ptr.verify(original_model) catch |err| {
            if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return err;
        };
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);

        if (!guard.check() or !winner_ptr.matches(original_model)) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }

        if (!ok) return error.InvalidPrimalProof;
        const out_proof = winner_ptr.*;
        tracker.best_proof = null;
        const nbhd = tracker.best_nbhd;
        if (stats) |s| {
            s.certified += 1;
            switch (nbhd) {
                .rins => s.rins_hits += 1,
                .dins => s.dins_hits += 1,
                .local_branching => s.local_branching_hits += 1,
                .guided_diving => s.guided_diving_hits += 1,
            }
        }
        return .{ .proof = out_proof, .neighborhood = nbhd };
    }
    return null;
}

/// Convenience wrapper when `original_model` and `node_model` are identical.
pub fn searchModel(
    g: Allocator,
    m: *const model.Model,
    lp: *const model.LpSolution,
    incumbent_x: []const f64,
    options: Options,
    stats: ?*Stats,
) !?Result {
    return search(g, m, m, lp, incumbent_x, null, options, stats);
}
