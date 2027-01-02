//! Zero-tolerance exact-rational certified primal heuristics (`extremum.exact_heuristic`).
//!
//! Deterministic, reproducible primal search built on dual zero-tolerance
//! verification (BOTH `certificate.Sum` AND checked `i128`/`i256` `Rational`
//! feasibility on every original row, variable bound, and integrality/binary
//! constraint):
//! - `certify`: independently verifies any candidate primal point `x` on linear
//!   `Model` `m` with zero tolerance and emits a self-contained `PrimalProof`.
//! - `search` / `searchModel`: deterministic primal heuristics from an optimal
//!   node LP relaxation:
//!   1. **Lock-guided exact rounding + constraint-repair + 1-flip polish**
//!      (using exact up/down constraint locks, solving residual continuous LPs
//!      for mixed-integer models, plus bounded adjacent-f64 micro-repair on
//!      continuous coordinates for inequality rows),
//!   2. **Lock-guided constraint-repair diving** (iterative fractional fixing
//!      with warm LP resolves and bounded opposite-bound backtracking),
//!   3. **Deterministic RINS** (fixing agreeing LP/incumbent integers and solving
//!      a tiny bounded single-threaded sub-MIP),
//!   4. **Deterministic local-branching polish** (Fischetti–Lodi Hamming-ball
//!      neighborhood around an incumbent).
//! - **ZERO-TOLERANCE ADMISSION**: No heuristic candidate with even a 1-ULP
//!   row/bound violation or fractional integer can EVER be admitted; every
//!   returned `PrimalProof` passes `PrimalProof.verify(&original)` before return.
//! - Pre-callback snapshots + post-callback `Clock.now` source-mutation rejection
//!   (`error.SourceMutated`), OOM-safe cleanup, and `1T == 4T` determinism.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const rp = @import("rational_presolve.zig");
const milp = @import("milp.zig");
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source changes during callbacks fail closed with `error.SourceMutated`.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const Strategy = enum {
    /// Direct zero-tolerance certification (`certify`) or already-integral LP point.
    direct,
    /// Lock-guided exact rounding + row-violation repair + 1-flip cost polish.
    lock_rounding,
    /// Lock-guided constraint-repair diving with warm LP resolves and backtracking.
    repair_diving,
    /// Deterministic Relaxation Induced Neighborhood Search (RINS) polish.
    rins_polish,
    /// Deterministic Fischetti–Lodi local-branching Hamming-ball polish.
    local_branching,
};

pub const Options = struct {
    lock_rounding: bool = true,
    repair_diving: bool = true,
    rins: bool = true,
    local_branching: bool = true,
    max_repair_steps: usize = 24,
    max_polish_flips: usize = 12,
    max_dive_steps: usize = 16,
    max_dive_backtracks: usize = 4,
    rins_max_free_vars: usize = 12,
    rins_max_nodes: usize = 12,
    local_branching_k: usize = 4,
    local_branching_max_vars: usize = 12,
    local_branching_max_nodes: usize = 10,
    /// Tolerance for internal residual continuous / diving LP solves.
    /// Final candidate admission ALWAYS enforces zero-tolerance exact verification.
    lp_tolerance: f64 = 1e-9,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    calls: usize = 0,
    candidates_tested: usize = 0,
    certified: usize = 0,
    admitted: usize = 0,
    lock_rounding_hits: usize = 0,
    repair_diving_hits: usize = 0,
    rins_hits: usize = 0,
    local_branching_hits: usize = 0,
    rejected_infeasible: usize = 0,
    rejected_domain: usize = 0,
    rejected_source: usize = 0,
    skipped_numerical: usize = 0,
    stopped_budget: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    search_ns: u64 = 0,
    verify_ns: u64 = 0,
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

fn budgetExceeded(o: Options, start: i128) bool {
    return GuardedClock.budgetExceeded(o.clock, o.max_time_ns, start);
}

fn magnitude(n: i128) !u128 {
    if (n == std.math.minInt(i128)) return error.Overflow;
    return @intCast(if (n < 0) -n else n);
}

fn bitWidth(n: u128) usize {
    return if (n == 0) 0 else @intCast(128 - @clz(n));
}

fn noteRational(stats: ?*Stats, q: R) void {
    const s = stats orelse return;
    s.max_num_bits = @max(s.max_num_bits, bitWidth(magnitude(q.num) catch return));
    s.max_den_bits = @max(s.max_den_bits, bitWidth(@intCast(q.den)));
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

fn sameModel(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        a.objective_offset != b.objective_offset or
        a.objective_sense != b.objective_sense or
        a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or
        a.cones.items.len != 0 or b.cones.items.len != 0)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |x, y| {
        if (x.lower != y.lower or x.upper != y.upper or x.cost != y.cost or x.kind != y.kind) return false;
    }
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (x.lower != y.lower or x.upper != y.upper or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| {
            if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
        }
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

fn scaledLpOptions(m: *const model.Model, base_tol: f64) simplex.Options {
    var tolerance: f64 = if (std.math.isFinite(base_tol) and base_tol > 0) base_tol else 1e-9;
    for (m.variables.items) |v| if (v.cost != 0) {
        tolerance = @min(tolerance, @abs(v.cost) * 0x1p-10);
    };
    for (m.constraints.items) |r| for (r.terms) |t| if (t.coefficient != 0) {
        tolerance = @min(tolerance, @abs(t.coefficient) * 0x1p-10);
    };
    return .{ .algorithm = .revised, .tolerance = @max(tolerance, std.math.nextAfter(f64, 0, 1)) };
}

fn solveLpClean(m: *const model.Model, opts: simplex.Options, basis: ?*const simplex.Basis) !model.LpSolution {
    return m.solveLpWarm(opts, basis) catch |err| {
        if (err != error.Singular and !(basis != null and err == error.UncertifiedSolution)) return err;
        var fallback = opts;
        fallback.algorithm = .dictionary;
        return m.solveLp(fallback);
    };
}

/// Self-contained zero-tolerance certificate of a primal MILP solution `x` on `source`.
/// Independently verified in BOTH `certificate.Sum` (exact binary64 accumulator)
/// AND checked `i128` / `i256` `Rational` arithmetic.
pub const PrimalProof = struct {
    allocator: Allocator,
    source: model.Model,
    x: []f64,
    x_exact: []R,
    exact_objective: R,
    /// Outward upper bound on exact normalized minimization objective (`exact_objective <= objective`).
    objective: f64,
    /// Outward lower bound on exact normalized minimization objective (`objective_lower_bound <= exact_objective`).
    objective_lower_bound: f64,
    strategy: Strategy,

    pub fn deinit(p: *PrimalProof) void {
        p.source.deinit();
        p.allocator.free(p.x);
        p.allocator.free(p.x_exact);
        p.* = undefined;
    }

    pub fn matches(p: *const PrimalProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Dual zero-tolerance verification against live `m`:
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. Every coordinate `x[j]` is finite, equals `x_exact[j]` via exact dyadic
    ///    `R.fromF64`, satisfies exact integrality / binary `{0, 1}` membership, and
    ///    satisfies variable bounds in BOTH `certificate.Sum` (tol = 0) AND `Rational`;
    /// 3. Every constraint row satisfies both lower and upper bounds in BOTH
    ///    `certificate.Sum` (tol = 0) AND exact `Rational`;
    /// 4. `exact_objective` equals exact `c^T x + objective_offset` and
    ///    `[objective_lower_bound, objective]` equals its exact outward binary64 enclosure.
    pub fn verify(p: *const PrimalProof, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        if (p.x.len != n or p.x_exact.len != n) return false;
        if (!p.exact_objective.valid()) return false;

        var obj_q = R.fromF64(m.objective_offset) catch return false;
        for (p.x, p.x_exact, m.variables.items) |vj, xq_stored, mv| {
            if (!std.math.isFinite(vj) or !xq_stored.valid()) return false;
            const xq = R.fromF64(vj) catch return false;
            if (!try xq_stored.eql(xq)) return false;

            if (mv.kind != .continuous) {
                if (vj != @round(vj) or xq.den != 1) return false;
            }
            if (mv.kind == .binary) {
                if ((vj != 0 and vj != 1) or (xq.num != 0 and xq.num != 1)) return false;
            }

            // 1. Zero-tolerance `certificate.Sum` variable bounds.
            var s = cert.Sum{};
            s.add(vj, 1);
            if (std.math.isFinite(mv.lower)) {
                var lo_chk = s;
                lo_chk.add(-mv.lower, 1);
                if (!lo_chk.nonNegative()) return false;
                const lo_q = R.fromF64(mv.lower) catch return false;
                if (rationalLess(xq, lo_q)) return false;
            }
            if (std.math.isFinite(mv.upper)) {
                var hi_chk = s;
                hi_chk.add(-mv.upper, 1);
                if (!hi_chk.nonPositive()) return false;
                const hi_q = R.fromF64(mv.upper) catch return false;
                if (rationalLess(hi_q, xq)) return false;
            }

            const cq = R.fromF64(mv.cost) catch return false;
            if (!cq.isZero() and !xq.isZero()) {
                obj_q = obj_q.add(cq.mul(xq) catch return false) catch return false;
            }
        }

        for (m.constraints.items) |r| {
            var row_sum = cert.Sum{};
            var row_q = R.zero;
            for (r.terms) |t| {
                if (t.variable >= n) return false;
                const xv = p.x[t.variable];
                row_sum.add(t.coefficient, xv);
                const tq = R.fromF64(t.coefficient) catch return false;
                const xq = p.x_exact[t.variable];
                if (!tq.isZero() and !xq.isZero()) {
                    row_q = row_q.add(tq.mul(xq) catch return false) catch return false;
                }
            }
            if (!row_sum.valid) return false;
            if (std.math.isFinite(r.lower)) {
                var lo_chk = row_sum;
                lo_chk.add(-r.lower, 1);
                if (!lo_chk.nonNegative()) return false;
                const lo_q = R.fromF64(r.lower) catch return false;
                if (rationalLess(row_q, lo_q)) return false;
            }
            if (std.math.isFinite(r.upper)) {
                var hi_chk = row_sum;
                hi_chk.add(-r.upper, 1);
                if (!hi_chk.nonPositive()) return false;
                const hi_q = R.fromF64(r.upper) catch return false;
                if (rationalLess(hi_q, row_q)) return false;
            }
        }

        if (!try p.exact_objective.eql(obj_q)) return false;
        const enc = obj_q.bounds() catch return false;
        if (!std.math.isFinite(p.objective) or !std.math.isFinite(p.objective_lower_bound)) return false;
        if (p.objective != enc.upper or p.objective_lower_bound != enc.lower) return false;
        return true;
    }
};

fn buildProofFromSnapshot(
    g: Allocator,
    orig: *const model.Model,
    candidate: []const f64,
    strategy: Strategy,
    options: Options,
    stats: ?*Stats,
) !PrimalProof {
    @setFloatMode(.strict);
    if (stats) |s| s.candidates_tested += 1;

    try validateLinearModel(orig);
    const n = orig.variables.items.len;
    if (candidate.len != n) return error.DimensionMismatch;

    // Fast dual check before allocating cloned `Model`.
    const x_exact = try g.alloc(R, n);
    var x_exact_owned = true;
    errdefer if (x_exact_owned) g.free(x_exact);

    var obj_q = R.fromF64(orig.objective_offset) catch |err| {
        if (stats) |s| s.rejected_domain += 1;
        return err;
    };
    noteRational(stats, obj_q);

    for (candidate, orig.variables.items, 0..) |vj, mv, j| {
        if (!std.math.isFinite(vj)) {
            if (stats) |s| s.rejected_infeasible += 1;
            return error.InvalidCandidate;
        }
        if (mv.kind != .continuous and vj != @round(vj)) {
            if (stats) |s| s.rejected_infeasible += 1;
            return error.InvalidCandidate;
        }
        if (mv.kind == .binary and vj != 0 and vj != 1) {
            if (stats) |s| s.rejected_infeasible += 1;
            return error.InvalidCandidate;
        }

        // Check 1: zero-tolerance `certificate.Sum` bounds.
        var s = cert.Sum{};
        s.add(vj, 1);
        if (std.math.isFinite(mv.lower)) {
            var lo_chk = s;
            lo_chk.add(-mv.lower, 1);
            if (!lo_chk.nonNegative()) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }
        if (std.math.isFinite(mv.upper)) {
            var hi_chk = s;
            hi_chk.add(-mv.upper, 1);
            if (!hi_chk.nonPositive()) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }

        // Check 2: exact `Rational` bounds & domain.
        const xq = R.fromF64(vj) catch |err| {
            if (stats) |st| st.rejected_domain += 1;
            return err;
        };
        if (mv.kind != .continuous and xq.den != 1) {
            if (stats) |st| st.rejected_infeasible += 1;
            return error.InvalidCandidate;
        }
        if (mv.kind == .binary and xq.num != 0 and xq.num != 1) {
            if (stats) |st| st.rejected_infeasible += 1;
            return error.InvalidCandidate;
        }
        if (std.math.isFinite(mv.lower)) {
            const lo_q = R.fromF64(mv.lower) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            if (rationalLess(xq, lo_q)) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }
        if (std.math.isFinite(mv.upper)) {
            const hi_q = R.fromF64(mv.upper) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            if (rationalLess(hi_q, xq)) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }
        x_exact[j] = xq;
        noteRational(stats, xq);

        const cq = R.fromF64(mv.cost) catch |err| {
            if (stats) |st| st.rejected_domain += 1;
            return err;
        };
        if (!cq.isZero() and !xq.isZero()) {
            const term = cq.mul(xq) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            obj_q = obj_q.add(term) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            noteRational(stats, obj_q);
        }
    }

    for (orig.constraints.items) |r| {
        var row_sum = cert.Sum{};
        var row_q = R.zero;
        for (r.terms) |t| {
            row_sum.add(t.coefficient, candidate[t.variable]);
            const tq = R.fromF64(t.coefficient) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            const xq = x_exact[t.variable];
            if (!tq.isZero() and !xq.isZero()) {
                const prod = tq.mul(xq) catch |err| {
                    if (stats) |st| st.rejected_domain += 1;
                    return err;
                };
                row_q = row_q.add(prod) catch |err| {
                    if (stats) |st| st.rejected_domain += 1;
                    return err;
                };
            }
        }
        if (!row_sum.valid) {
            if (stats) |st| st.rejected_domain += 1;
            return error.InvalidCandidate;
        }
        noteRational(stats, row_q);
        if (std.math.isFinite(r.lower)) {
            var lo_chk = row_sum;
            lo_chk.add(-r.lower, 1);
            if (!lo_chk.nonNegative()) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
            const lo_q = R.fromF64(r.lower) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            if (rationalLess(row_q, lo_q)) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }
        if (std.math.isFinite(r.upper)) {
            var hi_chk = row_sum;
            hi_chk.add(-r.upper, 1);
            if (!hi_chk.nonPositive()) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
            const hi_q = R.fromF64(r.upper) catch |err| {
                if (stats) |st| st.rejected_domain += 1;
                return err;
            };
            if (rationalLess(hi_q, row_q)) {
                if (stats) |st| st.rejected_infeasible += 1;
                return error.InvalidCandidate;
            }
        }
    }

    const enc = obj_q.bounds() catch |err| {
        if (stats) |st| st.rejected_domain += 1;
        return err;
    };

    const x_copy = try g.dupe(f64, candidate);
    var x_copy_owned = true;
    errdefer if (x_copy_owned) g.free(x_copy);

    var src_clone = try orig.clone(g);
    var src_clone_owned = true;
    errdefer if (src_clone_owned) src_clone.deinit();

    var proof = PrimalProof{
        .allocator = g,
        .source = src_clone,
        .x = x_copy,
        .x_exact = x_exact,
        .exact_objective = obj_q,
        .objective = enc.upper,
        .objective_lower_bound = enc.lower,
        .strategy = strategy,
    };
    src_clone_owned = false;
    x_exact_owned = false;
    x_copy_owned = false;
    errdefer proof.deinit();

    const v_start = stamp(options);
    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |st| st.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |st| st.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidPrimalProof;
    return proof;
}

/// Independently verify a candidate primal vector `candidate` on linear `Model` `m`
/// with zero tolerance (both `certificate.Sum` and exact `Rational`) and return a
/// self-contained `PrimalProof`. Rejects `Clock.now` source mutation via `error.SourceMutated`.
pub fn certify(
    g: Allocator,
    m: *const model.Model,
    candidate: []const f64,
    options: Options,
    stats: ?*Stats,
) !PrimalProof {
    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer source.deinit();

    const cand_snap = g.dupe(f64, candidate) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(cand_snap);

    const start = stamp(options);
    var proof = buildProofFromSnapshot(g, &source, cand_snap, .direct, options, stats) catch |err| {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            if (err == error.NotLinear or err == error.NonFinite or err == error.InvalidBounds or err == error.InvalidTerm or err == error.DimensionMismatch) {
                s.rejected_source += 1;
            }
        }
        return err;
    };
    errdefer proof.deinit();
    if (stats) |s| s.search_ns +|= elapsed(options, start);

    if (!proof.matches(m) or !sameF64Slice(cand_snap, candidate)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (stats) |s| s.certified += 1;
    return proof;
}

/// Alias for `certify`: independently verifies a candidate primal point `candidate`
/// on authoritative `Model` `m` with zero tolerance (both `certificate.Sum` and
/// checked `i128` / `i256` `Rational` row, bound, and integrality checks) and
/// `Clock.now` source-immutability guard (`error.SourceMutated`).
pub const certifyPrimalPoint = certify;

const VarInfo = struct {
    up_locks: usize = 0,
    down_locks: usize = 0,
    eff_lo: f64 = -model.inf,
    eff_hi: f64 = model.inf,
};

fn computeVarInfo(g: Allocator, m: *const model.Model) ![]VarInfo {
    const n = m.variables.items.len;
    const info = try g.alloc(VarInfo, n);
    for (m.variables.items, info) |v, *vi| {
        var lo = v.lower;
        var hi = v.upper;
        if (v.kind != .continuous) {
            if (std.math.isFinite(lo)) lo = @ceil(lo);
            if (std.math.isFinite(hi)) hi = @floor(hi);
            if (v.kind == .binary) {
                lo = @max(0.0, lo);
                hi = @min(1.0, hi);
            }
        }
        vi.* = .{ .up_locks = 0, .down_locks = 0, .eff_lo = lo, .eff_hi = hi };
    }
    for (m.constraints.items) |r| {
        const has_hi = std.math.isFinite(r.upper);
        const has_lo = std.math.isFinite(r.lower);
        for (r.terms) |t| {
            if (t.coefficient == 0) continue;
            if (has_hi) {
                if (t.coefficient > 0) info[t.variable].up_locks += 1 else info[t.variable].down_locks += 1;
            }
            if (has_lo) {
                if (t.coefficient > 0) info[t.variable].down_locks += 1 else info[t.variable].up_locks += 1;
            }
        }
    }
    return info;
}

fn clampInteger(val: f64, lo: f64, hi: f64) f64 {
    var r = @round(val);
    if (std.math.isFinite(lo) and r < lo) r = lo;
    if (std.math.isFinite(hi) and r > hi) r = hi;
    return if (r == 0) 0 else r;
}

const BestTracker = struct {
    proof: ?PrimalProof = null,
    best_obj: ?R = null,
    cur_inc: ?[]f64 = null,
    allocator: Allocator,

    fn deinit(bt: *BestTracker) void {
        if (bt.proof) |*p| p.deinit();
        if (bt.cur_inc) |ci| bt.allocator.free(ci);
    }

    fn tryOffer(
        bt: *BestTracker,
        orig: *const model.Model,
        cand: []const f64,
        strategy: Strategy,
        options: Options,
        stats: ?*Stats,
    ) Allocator.Error!bool {
        var proof = buildProofFromSnapshot(bt.allocator, orig, cand, strategy, options, stats) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        if (bt.best_obj) |cur_best| {
            if (!rationalLess(proof.exact_objective, cur_best)) {
                proof.deinit();
                return false;
            }
        }
        const inc_copy = bt.allocator.dupe(f64, proof.x) catch |err| {
            proof.deinit();
            return err;
        };
        if (bt.proof) |*old| old.deinit();
        if (bt.cur_inc) |old_inc| bt.allocator.free(old_inc);
        bt.best_obj = proof.exact_objective;
        bt.proof = proof;
        bt.cur_inc = inc_copy;
        return true;
    }
};

fn tryContinuousMicroRepair(
    g: Allocator,
    orig: *const model.Model,
    reference: []const f64,
    strategy: Strategy,
    options: Options,
    stats: ?*Stats,
    tracker: *BestTracker,
) !bool {
    var axes: [4]usize = undefined;
    var count: usize = 0;
    var trials: usize = 1;
    for (reference, orig.variables.items, 0..) |v, mv, j| {
        if (!std.math.isFinite(v)) return false;
        if (mv.kind == .continuous) {
            if (count == axes.len) return false;
            axes[count] = j;
            count += 1;
            trials *= 3;
        }
    }
    if (count == 0) return false;
    const cand = try g.dupe(f64, reference);
    defer g.free(cand);
    for (1..trials) |trial| {
        var digits = trial;
        for (axes[0..count]) |j| {
            cand[j] = switch (digits % 3) {
                0 => reference[j],
                1 => std.math.nextAfter(f64, reference[j], -model.inf),
                2 => std.math.nextAfter(f64, reference[j], model.inf),
                else => unreachable,
            };
            digits /= 3;
        }
        if (try tracker.tryOffer(orig, cand, strategy, options, stats)) return true;
    }
    return false;
}

/// Evaluates an integer assignment `int_cand` (with continuous coordinates as initial guess):
/// 1. Attempts direct zero-tolerance certification first (zero LP solves on pure-integer models
///    or already-feasible mixed points);
/// 2. If continuous variables exist, substitutes fixed integer/binary values into a compact
///    continuous-only residual LP (folding unit-coefficient single-continuous rows into variable
///    bounds and rejecting pure-integer row violations in O(nnz)), solves it cleanly, and
///    certifies the reconstructed full point with zero tolerance on `orig`.
fn evaluateFixedIntegers(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    int_cand: []const f64,
    has_continuous: bool,
    lp_opts: simplex.Options,
    warm_basis: ?*?simplex.Basis,
    strategy: Strategy,
    options: Options,
    stats: ?*Stats,
    tracker: *BestTracker,
) !bool {
    _ = warm_basis;
    // Fast direct check (always exact; sufficient for pure-integer models!).
    if (try tracker.tryOffer(orig, int_cand, strategy, options, stats)) return true;
    if (!has_continuous) return false;

    const n = orig.variables.items.len;
    // Validate fixed integer/binary coordinates against original bounds first.
    for (orig.variables.items, int_cand) |mv, val| if (mv.kind != .continuous) {
        if (!std.math.isFinite(val) or val != @round(val)) return false;
        if (mv.kind == .binary and val != 0 and val != 1) return false;
        if (std.math.isFinite(mv.lower) and val < mv.lower) return false;
        if (std.math.isFinite(mv.upper) and val > mv.upper) return false;
    };

    // Build compact continuous-only residual LP from `orig` (skipping redundant cutting planes).
    var cont_model = model.Model.init(g);
    defer cont_model.deinit();
    cont_model.objective_sense = orig.objective_sense;

    const var_to_cont = try g.alloc(?usize, n);
    defer g.free(var_to_cont);
    @memset(var_to_cont, null);

    var cont_to_var: std.ArrayList(usize) = .empty;
    defer cont_to_var.deinit(g);

    for (orig.variables.items, node_snap.variables.items, 0..) |ov, nv, j| {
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

    for (orig.constraints.items) |r| {
        var int_act = cert.Sum{};
        row_terms.clearRetainingCapacity();
        for (r.terms) |t| {
            if (var_to_cont[t.variable]) |cid| {
                try row_terms.append(g, .{ .variable = cid, .coefficient = t.coefficient });
            } else {
                int_act.add(t.coefficient, int_cand[t.variable]);
            }
        }
        if (!int_act.valid) return false;

        if (row_terms.items.len == 0) {
            // Pure-integer row: verify with zero tolerance immediately (no LP solve needed!).
            if (std.math.isFinite(r.lower)) {
                var chk = int_act;
                chk.add(-r.lower, 1);
                if (!chk.nonNegative()) return false;
            }
            if (std.math.isFinite(r.upper)) {
                var chk = int_act;
                chk.add(-r.upper, 1);
                if (!chk.nonPositive()) return false;
            }
            continue;
        }

        const shift_lo: f64 = if (std.math.isFinite(r.lower)) blk: {
            var s = int_act;
            s.negative = !s.negative;
            s.add(r.lower, 1);
            break :blk s.value() orelse return false;
        } else -model.inf;

        const shift_hi: f64 = if (std.math.isFinite(r.upper)) blk: {
            var s = int_act;
            s.negative = !s.negative;
            s.add(r.upper, 1);
            break :blk s.value() orelse return false;
        } else model.inf;

        if (shift_lo > shift_hi) return false;

        // Fold exact unit-coefficient single-continuous rows (e.g., VUB `q_t - M*y_t <= 0`)
        // directly into continuous variable bounds to shrink the residual LP!
        if (row_terms.items.len == 1) {
            const rt = row_terms.items[0];
            if (rt.coefficient == 1.0) {
                const cv = &cont_model.variables.items[rt.variable];
                if (std.math.isFinite(shift_lo)) cv.lower = @max(cv.lower, shift_lo);
                if (std.math.isFinite(shift_hi)) cv.upper = @min(cv.upper, shift_hi);
                if (cv.lower > cv.upper) return false;
                continue;
            } else if (rt.coefficient == -1.0) {
                const cv = &cont_model.variables.items[rt.variable];
                if (std.math.isFinite(shift_hi)) cv.lower = @max(cv.lower, -shift_hi);
                if (std.math.isFinite(shift_lo)) cv.upper = @min(cv.upper, -shift_lo);
                if (cv.lower > cv.upper) return false;
                continue;
            }
        }

        _ = try cont_model.addConstraint(row_terms.items, shift_lo, shift_hi);
    }

    var res = solveLpClean(&cont_model, lp_opts, null) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (stats) |s| s.skipped_numerical += 1;
        return false;
    };
    defer res.deinit();
    if (res.status != .optimal) return false;

    const full = try g.dupe(f64, int_cand);
    defer g.free(full);
    for (cont_to_var.items, res.x) |orig_j, xv| full[orig_j] = xv;

    if (try tracker.tryOffer(orig, full, strategy, options, stats)) return true;
    return tryContinuousMicroRepair(g, orig, full, strategy, options, stats, tracker);
}

fn rowViolationSum(m: *const model.Model, x: []const f64) f64 {
    @setFloatMode(.strict);
    var total: f64 = 0;
    for (m.constraints.items) |r| {
        var sum = cert.Sum{};
        for (r.terms) |t| sum.add(t.coefficient, x[t.variable]);
        const val = sum.value() orelse return model.inf;
        if (std.math.isFinite(r.upper) and val > r.upper) total += val - r.upper;
        if (std.math.isFinite(r.lower) and val < r.lower) total += r.lower - val;
    }
    return total;
}

fn greedyRowRepair(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    info: []const VarInfo,
    seed: []const f64,
    has_continuous: bool,
    lp_opts: simplex.Options,
    warm_basis: ?*?simplex.Basis,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *BestTracker,
) !bool {
    @setFloatMode(.strict);
    if (options.max_repair_steps == 0) return false;
    const work = try g.dupe(f64, seed);
    defer g.free(work);

    for (0..options.max_repair_steps) |_| {
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            return false;
        }
        // Find first violated row deterministically.
        var viol_row: ?usize = null;
        var viol_dir: i8 = 0; // +1: exceeded upper (need smaller lhs), -1: below lower (need larger lhs)
        for (node_snap.constraints.items, 0..) |r, ri| {
            var sum = cert.Sum{};
            for (r.terms) |t| sum.add(t.coefficient, work[t.variable]);
            if (std.math.isFinite(r.upper)) {
                var hi_chk = sum;
                hi_chk.add(-r.upper, 1);
                if (!hi_chk.nonPositive()) {
                    viol_row = ri;
                    viol_dir = 1;
                    break;
                }
            }
            if (std.math.isFinite(r.lower)) {
                var lo_chk = sum;
                lo_chk.add(-r.lower, 1);
                if (!lo_chk.nonNegative()) {
                    viol_row = ri;
                    viol_dir = -1;
                    break;
                }
            }
        }
        const ri = viol_row orelse {
            return evaluateFixedIntegers(g, orig, node_snap, work, has_continuous, lp_opts, warm_basis, .lock_rounding, options, stats, tracker);
        };

        const row = node_snap.constraints.items[ri];
        var best_var: ?usize = null;
        var best_val: f64 = 0;
        var best_viol: f64 = model.inf;
        var best_cost_delta: f64 = model.inf;

        for (row.terms) |t| {
            const j = t.variable;
            const mv = node_snap.variables.items[j];
            if (mv.kind == .continuous or t.coefficient == 0) continue;
            // Choose direction that reduces violation on row `ri`.
            const need_decrease_var = (viol_dir > 0 and t.coefficient > 0) or (viol_dir < 0 and t.coefficient < 0);
            const cur = work[j];
            const next_val = if (need_decrease_var) cur - 1.0 else cur + 1.0;
            if (std.math.isFinite(info[j].eff_lo) and next_val < info[j].eff_lo) continue;
            if (std.math.isFinite(info[j].eff_hi) and next_val > info[j].eff_hi) continue;

            work[j] = next_val;
            const v_after = rowViolationSum(node_snap, work);
            work[j] = cur;

            const cost_delta = mv.cost * (next_val - cur);
            const better = if (best_var == null)
                true
            else if (v_after < best_viol - 1e-12)
                true
            else if (@abs(v_after - best_viol) <= 1e-12 and cost_delta < best_cost_delta - 1e-12)
                true
            else
                false;
            if (better) {
                best_var = j;
                best_val = next_val;
                best_viol = v_after;
                best_cost_delta = cost_delta;
            }
        }

        const j = best_var orelse break;
        work[j] = best_val;
        if (best_viol == 0) {
            return evaluateFixedIntegers(g, orig, node_snap, work, has_continuous, lp_opts, warm_basis, .lock_rounding, options, stats, tracker);
        }
    }

    // Even if continuous variables caused remaining apparent violations, test the repaired integer skeleton.
    if (has_continuous) {
        return evaluateFixedIntegers(g, orig, node_snap, work, true, lp_opts, warm_basis, .lock_rounding, options, stats, tracker);
    }
    return false;
}

fn runLockRounding(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    info: []const VarInfo,
    x_lp: []const f64,
    has_continuous: bool,
    lp_opts: simplex.Options,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *BestTracker,
) !void {
    @setFloatMode(.strict);
    const n = node_snap.variables.items.len;
    const cand = try g.alloc(f64, n);
    defer g.free(cand);
    const prof0 = try g.alloc(f64, n);
    defer g.free(prof0);
    const prof1 = try g.alloc(f64, n);
    defer g.free(prof1);

    var seen_profiles: [4]?[]f64 = .{ null, null, null, null };
    defer for (seen_profiles) |sp| if (sp) |sl| g.free(sl);
    var n_seen: usize = 0;
    var warm_basis: ?simplex.Basis = null;
    defer if (warm_basis) |*wb| wb.deinit();

    for (0..4) |profile| {
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            return;
        }
        for (node_snap.variables.items, x_lp, info, 0..) |mv, xv, vi, j| {
            if (mv.kind == .continuous) {
                cand[j] = xv;
                continue;
            }
            const raw: f64 = if (xv == @round(xv)) xv else switch (profile) {
                0 => blk: {
                    // Strict lock-preferred rounding
                    if (vi.up_locks == 0 and vi.down_locks > 0) break :blk @ceil(xv);
                    if (vi.down_locks == 0 and vi.up_locks > 0) break :blk @floor(xv);
                    if (vi.up_locks < vi.down_locks) break :blk @ceil(xv);
                    if (vi.down_locks < vi.up_locks) break :blk @floor(xv);
                    if (mv.cost > 0) break :blk @floor(xv);
                    if (mv.cost < 0) break :blk @ceil(xv);
                    break :blk @round(xv);
                },
                1 => blk: {
                    // Zero-lock override + nearest rounding
                    if (vi.up_locks == 0 and vi.down_locks > 0) break :blk @ceil(xv);
                    if (vi.down_locks == 0 and vi.up_locks > 0) break :blk @floor(xv);
                    break :blk @round(xv);
                },
                2 => @floor(xv),
                3 => @ceil(xv),
                else => unreachable,
            };
            cand[j] = clampInteger(raw, vi.eff_lo, vi.eff_hi);
        }
        if (profile == 0) @memcpy(prof0, cand);
        if (profile == 1) @memcpy(prof1, cand);

        // Deduplicate integer skeleton across profiles so identical points are evaluated once.
        var dup = false;
        for (seen_profiles[0..n_seen]) |prev_opt| {
            const prev = prev_opt.?;
            var same_int = true;
            for (node_snap.variables.items, prev, cand) |mv, a, b| {
                if (mv.kind != .continuous and a != b) {
                    same_int = false;
                    break;
                }
            }
            if (same_int) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        seen_profiles[n_seen] = try g.dupe(f64, cand);
        n_seen += 1;

        _ = try evaluateFixedIntegers(g, orig, node_snap, cand, has_continuous, lp_opts, &warm_basis, .lock_rounding, options, stats, tracker);
    }

    // If no direct rounding profile succeeded, attempt deterministic row-violation greedy repair.
    if (tracker.cur_inc == null) {
        _ = try greedyRowRepair(g, orig, node_snap, info, prof0, has_continuous, lp_opts, &warm_basis, options, start, stats, tracker);
        if (tracker.cur_inc == null) {
            _ = try greedyRowRepair(g, orig, node_snap, info, prof1, has_continuous, lp_opts, &warm_basis, options, start, stats, tracker);
        }
    }

    // Bounded deterministic 1-flip cost-improving polish on any newly certified point.
    if (tracker.cur_inc != null and options.max_polish_flips > 0) {
        const FlipCand = struct { variable: usize, target: f64, score: f64 };
        var flips: std.ArrayList(FlipCand) = .empty;
        defer flips.deinit(g);

        const cur = tracker.cur_inc.?;
        for (node_snap.variables.items, info, 0..) |mv, vi, j| {
            if (mv.kind == .continuous or mv.cost == 0) continue;
            if (mv.cost > 0) {
                const nxt = cur[j] - 1.0;
                if (!std.math.isFinite(vi.eff_lo) or nxt >= vi.eff_lo) {
                    // Prioritize flips aligned with LP relaxation + high cost saving.
                    const lp_pull = @max(0.0, cur[j] - x_lp[j]);
                    try flips.append(g, .{ .variable = j, .target = if (nxt == 0) 0 else nxt, .score = mv.cost * (0.25 + lp_pull) });
                }
            } else {
                const nxt = cur[j] + 1.0;
                if (!std.math.isFinite(vi.eff_hi) or nxt <= vi.eff_hi) {
                    const lp_pull = @max(0.0, x_lp[j] - cur[j]);
                    try flips.append(g, .{ .variable = j, .target = if (nxt == 0) 0 else nxt, .score = (-mv.cost) * (0.25 + lp_pull) });
                }
            }
        }
        std.mem.sort(FlipCand, flips.items, {}, struct {
            fn less(_: void, a: FlipCand, b: FlipCand) bool {
                if (a.score != b.score) return a.score > b.score;
                return a.variable < b.variable;
            }
        }.less);

        const max_tries = @min(flips.items.len, options.max_polish_flips);
        for (flips.items[0..max_tries]) |fl| {
            if (budgetExceeded(options, start)) {
                if (stats) |s| s.stopped_budget += 1;
                break;
            }
            @memcpy(cand, tracker.cur_inc.?);
            cand[fl.variable] = fl.target;
            _ = try evaluateFixedIntegers(g, orig, node_snap, cand, has_continuous, lp_opts, &warm_basis, .lock_rounding, options, stats, tracker);
        }
    }
}

fn runRepairDiving(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    info: []const VarInfo,
    lp_snap_x: []const f64,
    has_continuous: bool,
    lp_opts: simplex.Options,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *BestTracker,
) !void {
    @setFloatMode(.strict);
    if (options.max_dive_steps == 0) return;

    // Two complementary deterministic dive modes:
    //   mode 0: lock-guided direction (favors zero-lock / fewer-lock rounding);
    //   mode 1: fractional-nearest direction (only if mode 0 didn't find an incumbent).
    const max_modes: usize = 2;
    for (0..max_modes) |mode| {
        if (mode == 1 and tracker.cur_inc != null) break;
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            return;
        }

        var work = try node_snap.clone(g);
        defer work.deinit();

        var lp_owned: ?model.LpSolution = null;
        defer if (lp_owned) |*l| l.deinit();

        var cur_x: []const f64 = lp_snap_x;
        var cur_basis: ?*const simplex.Basis = null;
        var backtracks: usize = 0;

        for (0..options.max_dive_steps) |_| {
            if (budgetExceeded(options, start)) {
                if (stats) |s| s.stopped_budget += 1;
                return;
            }

            // Pick next fractional integer variable deterministically.
            var chosen: ?usize = null;
            var best_priority: i32 = -1;
            var best_dist: f64 = model.inf;
            var chosen_up: bool = false;

            for (cur_x, work.variables.items, info, 0..) |xv, mv, vi, j| {
                if (mv.kind == .continuous) continue;
                const fl = @floor(xv);
                const ce = @ceil(xv);
                if (xv == @round(xv) or fl < mv.lower or ce > mv.upper) continue;

                const go_up: bool = if (mode == 0) blk: {
                    if (vi.up_locks == 0 and vi.down_locks > 0) break :blk true;
                    if (vi.down_locks == 0 and vi.up_locks > 0) break :blk false;
                    if (vi.up_locks < vi.down_locks) break :blk true;
                    if (vi.down_locks < vi.up_locks) break :blk false;
                    break :blk (ce - xv < xv - fl);
                } else (ce - xv < xv - fl);

                const dist = if (go_up) ce - xv else xv - fl;
                const prio: i32 = if (mode == 0 and ((go_up and vi.up_locks == 0) or (!go_up and vi.down_locks == 0))) 1 else 0;
                if (chosen == null or prio > best_priority or (prio == best_priority and dist < best_dist - 1e-12)) {
                    chosen = j;
                    best_priority = prio;
                    best_dist = dist;
                    chosen_up = go_up;
                }
            }

            const j = chosen orelse {
                // All integer/binary variables are integral!
                _ = try evaluateFixedIntegers(g, orig, &work, cur_x, has_continuous, lp_opts, null, .repair_diving, options, stats, tracker);
                break;
            };

            const xv = cur_x[j];
            const old_lo = work.variables.items[j].lower;
            const old_hi = work.variables.items[j].upper;
            if (chosen_up) {
                work.variables.items[j].lower = @max(old_lo, @ceil(xv));
            } else {
                work.variables.items[j].upper = @min(old_hi, @floor(xv));
            }

            var next_lp = solveLpClean(&work, lp_opts, cur_basis) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (stats) |s| s.skipped_numerical += 1;
                break;
            };

            if (next_lp.status == .infeasible and backtracks < options.max_dive_backtracks) {
                next_lp.deinit();
                backtracks += 1;
                // Constraint-repair backtrack: try the opposite bound on `j`.
                work.variables.items[j].lower = old_lo;
                work.variables.items[j].upper = old_hi;
                if (chosen_up) {
                    work.variables.items[j].upper = @min(old_hi, @floor(xv));
                } else {
                    work.variables.items[j].lower = @max(old_lo, @ceil(xv));
                }
                next_lp = solveLpClean(&work, lp_opts, cur_basis) catch |err| {
                    if (err == error.OutOfMemory) return err;
                    if (stats) |s| s.skipped_numerical += 1;
                    break;
                };
            }

            if (next_lp.status != .optimal) {
                next_lp.deinit();
                break;
            }

            if (lp_owned) |*old_lp| old_lp.deinit();
            lp_owned = next_lp;
            cur_x = lp_owned.?.x;
            cur_basis = if (lp_owned.?.proof.basis) |*b| b else null;

            // Check immediately if the updated LP point is already feasible & integral.
            if (try tracker.tryOffer(orig, cur_x, .repair_diving, options, stats)) {
                break;
            }
        }
    }
}

fn subMilpOptions(max_nodes: usize, tol: f64) milp.Options {
    return .{
        .max_nodes = @max(1, max_nodes),
        .tolerance = if (std.math.isFinite(tol) and tol > 0) @max(tol, 1e-7) else 1e-7,
        .threads = 1,
        .strong_candidates = 0,
        .reliability = 1,
        .branching = .pseudocost,
        .diving = false,
        .cuts = false,
        .cut_rounds = 0,
        .pump_iterations = 0,
        .exact_presolve = false,
        .exact_probe = false,
        .exact_coeff_tighten = false,
        .exact_cover = false,
        .exact_mir = false,
        .exact_rc_fix = false,
        .exact_gmi = false,
        .exact_dual_bound = false,
        .exact_primal_heuristic = false,
    };
}

const PolishError = error{ OutOfMemory, InvalidBounds, InvalidTerm, UnrepresentableCoefficient };

fn runRinsPolish(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    x_lp: []const f64,
    inc_x: []const f64,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *BestTracker,
) PolishError!bool {
    @setFloatMode(.strict);
    if (options.rins_max_nodes == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    var n_fixed: usize = 0;
    var n_free: usize = 0;
    for (node_snap.variables.items, x_lp, inc_x) |mv, xl, xi| {
        if (mv.kind == .continuous) continue;
        if (mv.lower == mv.upper) continue; // Already fixed in node_snap.
        if (@abs(xl - xi) <= 1e-6 and xi >= mv.lower and xi <= mv.upper) {
            n_fixed += 1;
        } else {
            n_free += 1;
        }
    }
    if (n_fixed == 0 or n_free == 0 or n_free > options.rins_max_free_vars) return false;

    var sub = try node_snap.clone(g);
    defer sub.deinit();
    for (sub.variables.items, x_lp, inc_x) |*mv, xl, xi| {
        if (mv.kind == .continuous or mv.lower == mv.upper) continue;
        if (@abs(xl - xi) <= 1e-6 and xi >= mv.lower and xi <= mv.upper) {
            mv.lower = xi;
            mv.upper = xi;
        }
    }

    var sub_sol = milp.solve(&sub, subMilpOptions(options.rins_max_nodes, options.lp_tolerance)) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (stats) |s| s.skipped_numerical += 1;
        return false;
    };
    defer sub_sol.deinit();

    if (sub_sol.status == .optimal or (sub_sol.status == .node_limit and sub_sol.objective < model.inf)) {
        return tracker.tryOffer(orig, sub_sol.x, .rins_polish, options, stats);
    }
    return false;
}

fn runLocalBranchingPolish(
    g: Allocator,
    orig: *const model.Model,
    node_snap: *const model.Model,
    info: []const VarInfo,
    inc_x: []const f64,
    options: Options,
    start: i128,
    stats: ?*Stats,
    tracker: *BestTracker,
) PolishError!bool {
    @setFloatMode(.strict);
    if (options.local_branching_max_nodes == 0 or options.local_branching_k == 0) return false;
    if (budgetExceeded(options, start)) {
        if (stats) |s| s.stopped_budget += 1;
        return false;
    }

    // Ensure incumbent lies inside `node_snap`'s variable bounds so the Hamming ball is centered inside `node_snap`.
    for (node_snap.variables.items, inc_x) |mv, xi| {
        if (std.math.isFinite(mv.lower) and xi < mv.lower) return false;
        if (std.math.isFinite(mv.upper) and xi > mv.upper) return false;
    }

    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    var ones_count: usize = 0;

    for (node_snap.variables.items, info, inc_x, 0..) |mv, vi, xi, j| {
        if (mv.kind == .continuous) continue;
        if (vi.eff_lo == 0 and vi.eff_hi == 1 and (xi == 0 or xi == 1)) {
            if (xi == 0) {
                try terms.append(g, .{ .variable = j, .coefficient = 1.0 });
            } else {
                try terms.append(g, .{ .variable = j, .coefficient = -1.0 });
                ones_count += 1;
            }
        }
    }
    if (terms.items.len < 2 or terms.items.len > options.local_branching_max_vars) return false;

    const k = @min(options.local_branching_k, terms.items.len - 1);
    const rhs_i: i64 = @as(i64, @intCast(k)) - @as(i64, @intCast(ones_count));

    var sub = try node_snap.clone(g);
    defer sub.deinit();
    _ = try sub.addConstraint(terms.items, -model.inf, @floatFromInt(rhs_i));

    var sub_sol = milp.solve(&sub, subMilpOptions(options.local_branching_max_nodes, options.lp_tolerance)) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (stats) |s| s.skipped_numerical += 1;
        return false;
    };
    defer sub_sol.deinit();

    if (sub_sol.status == .optimal or (sub_sol.status == .node_limit and sub_sol.objective < model.inf)) {
        return tracker.tryOffer(orig, sub_sol.x, .local_branching, options, stats);
    }
    return false;
}

/// Deterministic zero-tolerance certified primal search at a node LP relaxation.
/// - `original_model`: authoritative original MILP model (every returned `PrimalProof`
///   is verified with zero tolerance against `original_model`).
/// - `node_model`: current root/subtree model matching `lp.source`.
/// - `incumbent_x`: optional existing feasible incumbent (if provided, must itself be
///   exact-feasible on `original_model`; returns a `PrimalProof` ONLY if strictly better).
/// - Rejects `Clock.now` source mutations with `error.SourceMutated`.
pub fn search(
    g: Allocator,
    original_model: *const model.Model,
    node_model: *const model.Model,
    lp: *const model.LpSolution,
    incumbent_x: ?[]const f64,
    options: Options,
    stats: ?*Stats,
) !?PrimalProof {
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

    const x_lp_snap = g.dupe(f64, lp.x) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(x_lp_snap);

    const inc_snap: ?[]f64 = if (incumbent_x) |ix| (g.dupe(f64, ix) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    }) else null;
    defer if (inc_snap) |is| g.free(is);

    const lp_status_snap = lp.status;
    const lp_source_matched_pre = sameModel(&node_snap, &lp.source);

    const start = stamp(options);

    validateLinearModel(&orig_snap) catch |err| {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    validateLinearModel(&node_snap) catch |err| {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    const n = orig_snap.variables.items.len;
    var lp_x_finite = true;
    for (x_lp_snap) |v| {
        if (!std.math.isFinite(v)) {
            lp_x_finite = false;
            break;
        }
    }
    if (!compatibleModels(&orig_snap, &node_snap) or lp_status_snap != .optimal or x_lp_snap.len != n or !lp_source_matched_pre or !lp_x_finite) {
        if (stats) |s| {
            s.search_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidSourceLp;
    }

    var tracker = BestTracker{ .allocator = g };
    defer tracker.deinit();

    // If an incumbent was supplied, verify it with zero tolerance to establish exact target objective.
    if (inc_snap) |is| {
        var inc_proof = buildProofFromSnapshot(g, &orig_snap, is, .direct, options, null) catch |err| {
            if (stats) |s| {
                s.search_ns +|= elapsed(options, start);
                if (err != error.OutOfMemory) s.rejected_infeasible += 1;
            }
            return err;
        };
        defer inc_proof.deinit();
        tracker.best_obj = inc_proof.exact_objective;
        tracker.cur_inc = try g.dupe(f64, inc_proof.x);
    }

    var has_integer = false;
    var has_continuous = false;
    for (orig_snap.variables.items) |mv| {
        if (mv.kind == .continuous) has_continuous = true else has_integer = true;
    }

    if (n > 0) {
        const info = try computeVarInfo(g, &node_snap);
        defer g.free(info);
        const lp_opts = scaledLpOptions(&node_snap, options.lp_tolerance);

        // 0. Direct check on `x_lp_snap` (in case LP relaxation is already integral).
        _ = try tracker.tryOffer(&orig_snap, x_lp_snap, .direct, options, stats);

        if (has_integer) {
            var stage_budget_hit = false;
            // 1. Lock-guided exact rounding + greedy row repair + 1-flip polish.
            if (options.lock_rounding) {
                if (budgetExceeded(options, start)) {
                    stage_budget_hit = true;
                } else {
                    try runLockRounding(g, &orig_snap, &node_snap, info, x_lp_snap, has_continuous, lp_opts, options, start, stats, &tracker);
                }
            }

            // 2. Lock-guided constraint-repair diving (runs when no fresh incumbent was found by lock rounding).
            if (!stage_budget_hit and options.repair_diving and tracker.proof == null) {
                if (budgetExceeded(options, start)) {
                    stage_budget_hit = true;
                } else {
                    try runRepairDiving(g, &orig_snap, &node_snap, info, x_lp_snap, has_continuous, lp_opts, options, start, stats, &tracker);
                }
            }

            // 3. Deterministic RINS polish when an incumbent exists.
            var rins_improved = false;
            if (!stage_budget_hit and options.rins and tracker.cur_inc != null) {
                if (budgetExceeded(options, start)) {
                    stage_budget_hit = true;
                } else {
                    const inc_snapshot = try g.dupe(f64, tracker.cur_inc.?);
                    defer g.free(inc_snapshot);
                    rins_improved = try runRinsPolish(g, &orig_snap, &node_snap, x_lp_snap, inc_snapshot, options, start, stats, &tracker);
                }
            }

            // 4. Deterministic local-branching Hamming-ball polish when an incumbent exists.
            if (!stage_budget_hit and options.local_branching and !rins_improved and tracker.cur_inc != null) {
                if (budgetExceeded(options, start)) {
                    stage_budget_hit = true;
                } else {
                    const inc_snapshot = try g.dupe(f64, tracker.cur_inc.?);
                    defer g.free(inc_snapshot);
                    _ = try runLocalBranchingPolish(g, &orig_snap, &node_snap, info, inc_snapshot, options, start, stats, &tracker);
                }
            }
            if (stage_budget_hit) {
                if (stats) |s| s.stopped_budget += 1;
            }
        }
    }

    if (stats) |s| s.search_ns +|= elapsed(options, start);

    // Post-callback source-mutation check (ALWAYS runs, even when no improved incumbent was found!).
    const inc_ok = if (inc_snap) |is|
        (if (incumbent_x) |ix| sameF64Slice(is, ix) else false)
    else
        (incumbent_x == null);

    if (GuardedClock.upstreamMutated(options.clock) or
        !sameModel(&orig_snap, original_model) or
        !sameModel(&node_snap, node_model) or
        !sameModel(&node_snap, &lp.source) or
        lp.status != lp_status_snap or
        !sameF64Slice(x_lp_snap, lp.x) or
        !inc_ok)
    {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return null;
    }
    if (tracker.proof) |*winner_ptr| {
        const v_start = stamp(options);
        const ok = winner_ptr.verify(original_model) catch |err| {
            if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
            return err;
        };
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        if (!ok) return error.InvalidPrimalProof;

        // Re-check post-verify callback mutation!
        const inc_ok2 = if (inc_snap) |is|
            (if (incumbent_x) |ix| sameF64Slice(is, ix) else false)
        else
            (incumbent_x == null);
        if (GuardedClock.upstreamMutated(options.clock) or
            !winner_ptr.matches(original_model) or
            !sameModel(&node_snap, node_model) or
            !sameModel(&node_snap, &lp.source) or
            lp.status != lp_status_snap or
            !sameF64Slice(x_lp_snap, lp.x) or
            !inc_ok2)
        {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }

        const out = winner_ptr.*;
        tracker.proof = null;
        if (stats) |s| {
            s.certified += 1;
            switch (out.strategy) {
                .direct => {},
                .lock_rounding => s.lock_rounding_hits += 1,
                .repair_diving => s.repair_diving_hits += 1,
                .rins_polish => s.rins_hits += 1,
                .local_branching => s.local_branching_hits += 1,
            }
        }
        return out;
    }
    return null;
}

/// Convenience wrapper running `search` when `original_model` and `node_model` are the same `Model`.
pub fn searchModel(
    g: Allocator,
    m: *const model.Model,
    lp: *const model.LpSolution,
    incumbent_x: ?[]const f64,
    options: Options,
    stats: ?*Stats,
) !?PrimalProof {
    return search(g, m, m, lp, incumbent_x, options, stats);
}
