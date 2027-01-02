//! Checked exact-rational reduced-cost variable fixing (`extremum.exact_rc_fix`).
//!
//! Combines a verified `rational_dual.DualBound` (`y^T A + r = c`, exact LP lower
//! bound `z_D` in normalized minimization form) on a linear `Model` `m` with a
//! zero-tolerance verified integer-feasible incumbent `x_incumbent` (exact
//! objective `z_U` on `incumbent_source`, where `Feasible(m) subseteq Feasible(incumbent_source)`
//! and the objective function is identical):
//!
//! For every feasible point `x` of `m`:
//!   `z(x) >= z_D + sum_{r_j > 0} r_j (x_j - l_j) + sum_{r_j < 0} (-r_j) (u_j - x_j)`
//! where every summand is non-negative.
//!
//! Therefore, for every integer or binary variable `x_j`:
//! - If `r_j > 0` and `z_D <= z_U`, any feasible integer point with `z(x) <= z_U`
//!   satisfies `x_j <= u_cand = floor(l_j + (z_U - z_D) / r_j)`. Every integer
//!   `k >= u_cand + 1` satisfies the strict inequality `z_D + r_j (k - l_j) > z_U`
//!   (checked in exact `Rational`/`i256`), so equal-optimum ties (`== z_U`) are
//!   NEVER excluded!
//! - Symmetrically, if `r_j < 0` and `z_D <= z_U`, any feasible integer point
//!   with `z(x) <= z_U` satisfies `x_j >= l_cand = ceil(u_j - (z_U - z_D) / (-r_j))`,
//!   and every integer `k <= l_cand - 1` satisfies `z_D + (-r_j) (u_j - k) > z_U`.
//! - If `z_D > z_U`, or `u_cand < eff_lo_j`, or `l_cand > eff_hi_j`, then NO
//!   integer-feasible point of `m` can achieve `z(x) <= z_U`, reported cleanly as
//!   `Status.cutoff`.
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const rd = @import("rational_dual.zig");
const rp = @import("rational_presolve.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source mutations during callbacks fail closed with `error.SourceMutated`.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const Options = struct {
    dual_options: rd.Options = .{},
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Status = enum {
    /// `z_D <= z_U` and no integer/binary bound was tightened.
    unchanged,
    /// `z_D <= z_U` and at least one integer/binary bound was tightened inward.
    tightened,
    /// Every integer-feasible point in `m` has exact objective strictly worse than `z_U`.
    cutoff,
};

pub const Stats = struct {
    attempted: usize = 0,
    certified: usize = 0,
    tightened_calls: usize = 0,
    cutoff_calls: usize = 0,
    tightened_bounds: usize = 0,
    fixed_variables: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    rejected_incumbent: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    derive_ns: u64 = 0,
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
    return @intCast(128 - @clz(n));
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

fn rationalLessEq(a: R, b: R) bool {
    return !rationalLess(b, a);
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

/// Checks that `sub` is a valid bound/cut restriction of `base` with an identical
/// objective function (`Feasible(sub) subseteq Feasible(base)` and `z_sub(x) == z_base(x)`).
fn isRestrictionOf(sub: *const model.Model, base: *const model.Model) bool {
    if (sub.variables.items.len != base.variables.items.len or
        sub.constraints.items.len < base.constraints.items.len or
        sub.objective_offset != base.objective_offset or
        sub.objective_sense != base.objective_sense or
        sub.quadratic.items.len != 0 or base.quadratic.items.len != 0 or
        sub.cones.items.len != 0 or base.cones.items.len != 0)
    {
        return false;
    }
    for (sub.variables.items, base.variables.items) |sv, bv| {
        if (sv.cost != bv.cost or sv.kind != bv.kind) return false;
        if (sv.lower < bv.lower or sv.upper > bv.upper) return false;
    }
    for (sub.constraints.items[0..base.constraints.items.len], base.constraints.items) |sr, br| {
        if (sr.terms.len != br.terms.len) return false;
        if (sr.lower < br.lower or sr.upper > br.upper) return false;
        for (sr.terms, br.terms) |st, bt| {
            if (st.variable != bt.variable or st.coefficient != bt.coefficient) return false;
        }
    }
    return true;
}

/// Verifies zero-tolerance integer feasibility of `x` on `m` in BOTH `certificate.Sum`
/// (matching `milp.feasible(m, x, 0, true)`) AND checked `Rational` (`i128`/`i256`),
/// returning the exact rational normalized objective `c^T x + m.objective_offset`.
fn verifyIncumbentExact(m: *const model.Model, x: []const f64) !R {
    try validateLinearModel(m);
    const n = m.variables.items.len;
    if (x.len != n) return error.DimensionMismatch;

    var exact_obj = try R.fromF64(m.objective_offset);
    for (x, m.variables.items) |vj, b| {
        if (!std.math.isFinite(vj)) return error.InvalidIncumbent;
        if (b.kind != .continuous and vj != @round(vj)) return error.InvalidIncumbent;
        if (b.kind == .binary and vj != 0 and vj != 1) return error.InvalidIncumbent;

        // 1. Zero-tolerance `certificate.Sum` bound check (matches `milp.feasible` identically).
        var sum = cert.Sum{};
        sum.add(vj, 1);
        if (std.math.isFinite(b.lower)) {
            var lo_chk = sum;
            lo_chk.add(-b.lower, 1);
            if (!lo_chk.nonNegative()) return error.InvalidIncumbent;
        }
        if (std.math.isFinite(b.upper)) {
            var hi_chk = sum;
            hi_chk.add(-b.upper, 1);
            if (!hi_chk.nonPositive()) return error.InvalidIncumbent;
        }

        // 2. Exact `Rational` bound & domain check + objective accumulation.
        const xq = try R.fromF64(vj);
        if (b.kind != .continuous and xq.den != 1) return error.InvalidIncumbent;
        if (b.kind == .binary and xq.num != 0 and xq.num != 1) return error.InvalidIncumbent;
        if (std.math.isFinite(b.lower) and rationalLess(xq, try R.fromF64(b.lower))) return error.InvalidIncumbent;
        if (std.math.isFinite(b.upper) and rationalLess(try R.fromF64(b.upper), xq)) return error.InvalidIncumbent;

        const cq = try R.fromF64(b.cost);
        if (!cq.isZero() and !xq.isZero()) {
            exact_obj = try exact_obj.add(try cq.mul(xq));
        }
    }

    for (m.constraints.items) |r| {
        var row_sum = cert.Sum{};
        var row_q = R.zero;
        for (r.terms) |t| {
            row_sum.add(t.coefficient, x[t.variable]);
            const tq = try R.fromF64(t.coefficient);
            const xq = try R.fromF64(x[t.variable]);
            if (!tq.isZero() and !xq.isZero()) {
                row_q = try row_q.add(try tq.mul(xq));
            }
        }
        if (std.math.isFinite(r.lower)) {
            var lo_chk = row_sum;
            lo_chk.add(-r.lower, 1);
            if (!lo_chk.nonNegative()) return error.InvalidIncumbent;
            if (rationalLess(row_q, try R.fromF64(r.lower))) return error.InvalidIncumbent;
        }
        if (std.math.isFinite(r.upper)) {
            var hi_chk = row_sum;
            hi_chk.add(-r.upper, 1);
            if (!hi_chk.nonPositive()) return error.InvalidIncumbent;
            if (rationalLess(try R.fromF64(r.upper), row_q)) return error.InvalidIncumbent;
        }
    }

    return exact_obj;
}

const EffectiveIntDomain = struct {
    has_lo: bool,
    lo: R,
    has_hi: bool,
    hi: R,
    empty: bool,
};

fn effectiveIntDomain(v: model.Variable) !EffectiveIntDomain {
    std.debug.assert(v.kind != .continuous);
    var has_lo = std.math.isFinite(v.lower);
    var lo = if (has_lo) try rp.ceilInt(try R.fromF64(v.lower)) else R.zero;
    var has_hi = std.math.isFinite(v.upper);
    var hi = if (has_hi) try rp.floorInt(try R.fromF64(v.upper)) else R.zero;
    if (v.kind == .binary) {
        if (!has_lo or rationalLess(lo, R.zero)) {
            has_lo = true;
            lo = R.zero;
        }
        if (!has_hi or rationalLess(R.one, hi)) {
            has_hi = true;
            hi = R.one;
        }
    }
    const empty = has_lo and has_hi and rationalLess(hi, lo);
    return .{ .has_lo = has_lo, .lo = lo, .has_hi = has_hi, .hi = hi, .empty = empty };
}

fn cloneDualBound(g: Allocator, d: *const rd.DualBound) !rd.DualBound {
    var src = try d.source.clone(g);
    errdefer src.deinit();
    const y = try g.dupe(R, d.y);
    errdefer g.free(y);
    const rc = try g.dupe(R, d.rc);
    return .{
        .allocator = g,
        .source = src,
        .sense = d.sense,
        .y = y,
        .rc = rc,
        .exact_bound = d.exact_bound,
        .lower_bound = d.lower_bound,
        .source_exact_bound = d.source_exact_bound,
        .source_bound = d.source_bound,
        .reduced_dimension = d.reduced_dimension,
    };
}

/// Self-contained certificate of exact-rational reduced-cost variable fixing on `source`.
pub const RcFixProof = struct {
    allocator: Allocator,
    source: model.Model,
    incumbent_source: model.Model,
    dual: rd.DualBound,
    x_incumbent: []f64,
    incumbent_exact_obj: R,
    incumbent_obj: f64,
    incumbent_lower_bound: f64,
    tightened_lower: []f64,
    tightened_upper: []f64,
    status: Status,
    tightened_bounds: usize = 0,
    fixed_variables: usize = 0,
    cutoff_variable: ?usize = null,

    pub fn deinit(p: *RcFixProof) void {
        p.source.deinit();
        p.incumbent_source.deinit();
        p.dual.deinit();
        p.allocator.free(p.x_incumbent);
        p.allocator.free(p.tightened_lower);
        p.allocator.free(p.tightened_upper);
        p.* = undefined;
    }

    pub fn matches(p: *const RcFixProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently re-verifies in checked exact arithmetic (`Rational` / `i256`):
    /// 1. `source` matches `m` and `m` is a valid restriction of `incumbent_source`
    ///    with identical objective (`Feasible(m) subseteq Feasible(incumbent_source)`);
    /// 2. `x_incumbent` passes zero-tolerance `certificate.Sum` AND exact `Rational`
    ///    integer feasibility on `incumbent_source` with exact objective `z_U`;
    /// 3. `dual.verify(m)` certifies exact LP lower bound `z_D` and reduced costs `rc_j`;
    /// 4. Every tightened integer/binary bound satisfies the STRICT excess inequality
    ///    `z_D + |rc_j| * step > z_U` at the first excluded integer (`u_new + 1` or
    ///    `l_new - 1`), guaranteeing equal-optimum ties (`== z_U`) are NEVER excluded!
    pub fn verify(p: *const RcFixProof, m: *const model.Model) !bool {
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;
        validateLinearModel(&p.incumbent_source) catch return false;
        if (!isRestrictionOf(m, &p.incumbent_source)) return false;

        const n = m.variables.items.len;
        if (p.x_incumbent.len != n or p.tightened_lower.len != n or p.tightened_upper.len != n) return false;
        if (!p.incumbent_exact_obj.valid()) return false;
        if (!std.math.isFinite(p.incumbent_obj) or !std.math.isFinite(p.incumbent_lower_bound)) return false;

        const z_u = verifyIncumbentExact(&p.incumbent_source, p.x_incumbent) catch return false;
        if (!try z_u.eql(p.incumbent_exact_obj)) return false;
        const zu_bounds = try z_u.bounds();
        if (p.incumbent_obj != zu_bounds.upper or p.incumbent_lower_bound != zu_bounds.lower) return false;

        if (!(p.dual.verify(m) catch return false)) return false;
        const z_d = p.dual.exact_bound;

        if (p.status == .cutoff) {
            if (p.tightened_bounds != 0 or p.fixed_variables != 0) return false;
            for (m.variables.items, p.tightened_lower, p.tightened_upper) |mv, tlo, thi| {
                if (tlo != mv.lower or thi != mv.upper) return false;
            }
            if (rationalLess(z_u, z_d)) {
                return p.cutoff_variable == null;
            }
            const j = p.cutoff_variable orelse return false;
            if (j >= n) return false;
            const mv = m.variables.items[j];
            if (mv.kind == .continuous) return false;
            const dom = effectiveIntDomain(mv) catch return false;
            if (dom.empty) return true;
            const rc_j = p.dual.rc[j];
            if (rc_j.num > 0) {
                if (!dom.has_lo or !std.math.isFinite(mv.lower)) return false;
                const l_dual = R.fromF64(mv.lower) catch return false;
                const worst_at_lo = try z_d.add(try rc_j.mul(try dom.lo.sub(l_dual)));
                return rationalLess(z_u, worst_at_lo);
            } else if (rc_j.num < 0) {
                if (!dom.has_hi or !std.math.isFinite(mv.upper)) return false;
                const u_dual = R.fromF64(mv.upper) catch return false;
                const neg_rc = try rc_j.neg();
                const worst_at_hi = try z_d.add(try neg_rc.mul(try u_dual.sub(dom.hi)));
                return rationalLess(z_u, worst_at_hi);
            }
            return false;
        }

        // `.unchanged` or `.tightened`: must have z_D <= z_U and no cutoff_variable.
        if (!rationalLessEq(z_d, z_u) or p.cutoff_variable != null) return false;

        var changed_bounds: usize = 0;
        var newly_fixed: usize = 0;
        for (m.variables.items, p.tightened_lower, p.tightened_upper, p.dual.rc) |mv, tlo, thi, rc_j| {
            if (std.math.isNan(tlo) or std.math.isNan(thi) or tlo == model.inf or thi == -model.inf) return false;
            if (tlo > thi or tlo < mv.lower or thi > mv.upper) return false;

            if (mv.kind == .continuous) {
                if (tlo != mv.lower or thi != mv.upper) return false;
                continue;
            }

            if (tlo > mv.lower) {
                changed_bounds += 1;
                if (!std.math.isFinite(tlo) or tlo != @round(tlo)) return false;
                const q_lo = R.fromF64(tlo) catch return false;
                if (q_lo.den != 1) return false;
                if (mv.kind == .binary and (q_lo.num < 0 or q_lo.num > 1)) return false;

                // Either clamping wide binary lower < 0 to 0 alongside a proven `thi = 0 < mv.upper`,
                // OR proven strictly by `rc_j < 0`: `z_D + (-rc_j)*(u_dual - (q_lo - 1)) > z_U`!
                const is_bin_zero_clamp = (mv.kind == .binary and q_lo.num == 0 and thi == 0 and thi < mv.upper);
                if (!is_bin_zero_clamp) {
                    if (rc_j.num >= 0 or !std.math.isFinite(mv.upper)) return false;
                    const u_dual = R.fromF64(mv.upper) catch return false;
                    const q_prev = try q_lo.sub(R.one);
                    const neg_rc = try rc_j.neg();
                    const obj_at_prev = try z_d.add(try neg_rc.mul(try u_dual.sub(q_prev)));
                    if (!rationalLess(z_u, obj_at_prev)) return false;
                }
            }

            if (thi < mv.upper) {
                changed_bounds += 1;
                if (!std.math.isFinite(thi) or thi != @round(thi)) return false;
                const q_hi = R.fromF64(thi) catch return false;
                if (q_hi.den != 1) return false;
                if (mv.kind == .binary and (q_hi.num < 0 or q_hi.num > 1)) return false;

                // Either clamping wide binary upper > 1 to 1 alongside a proven `tlo = 1 > mv.lower`,
                // OR proven strictly by `rc_j > 0`: `z_D + rc_j*((q_hi + 1) - l_dual) > z_U`!
                const is_bin_one_clamp = (mv.kind == .binary and q_hi.num == 1 and tlo == 1 and tlo > mv.lower);
                if (!is_bin_one_clamp) {
                    if (rc_j.num <= 0 or !std.math.isFinite(mv.lower)) return false;
                    const l_dual = R.fromF64(mv.lower) catch return false;
                    const q_next = try q_hi.add(R.one);
                    const obj_at_next = try z_d.add(try rc_j.mul(try q_next.sub(l_dual)));
                    if (!rationalLess(z_u, obj_at_next)) return false;
                }
            }

            if (mv.lower < mv.upper and tlo == thi) newly_fixed += 1;
        }

        if (p.tightened_bounds != changed_bounds or p.fixed_variables != newly_fixed) return false;
        if (p.status == .tightened and changed_bounds == 0) return false;
        if (p.status == .unchanged and changed_bounds != 0) return false;
        return true;
    }
};

/// Derive a verified `RcFixProof` on `m` using an existing certified `DualBound`
/// and a zero-tolerance integer-feasible `x_incumbent` on `incumbent_model`
/// (pass `incumbent_model == m` for standalone root/model fixing, or `original`
/// when tightening a branch-and-bound subtree node `m`).
pub fn deriveSubtree(
    g: Allocator,
    m: *const model.Model,
    incumbent_model: *const model.Model,
    dual: *const rd.DualBound,
    x_incumbent: []const f64,
    options: Options,
    stats: ?*Stats,
) !RcFixProof {
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    if (stats) |s| s.attempted += 1;

    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    var source_owned = true;
    errdefer if (source_owned) source.deinit();

    var inc_source = incumbent_model.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    var inc_owned = true;
    errdefer if (inc_owned) inc_source.deinit();

    var dual_copy = cloneDualBound(g, dual) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    var dual_owned = true;
    errdefer if (dual_owned) dual_copy.deinit();

    const x_copy = g.dupe(f64, x_incumbent) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_incumbent += 1;
        }
        return err;
    };
    var slices_owned = true;
    errdefer if (slices_owned) g.free(x_copy);

    const start = stamp(options);

    validateLinearModel(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    validateLinearModel(&inc_source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    if (!isRestrictionOf(&source, &inc_source)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.IncompatibleIncumbentModel;
    }

    const z_u = verifyIncumbentExact(&inc_source, x_copy) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            if (err == error.Overflow or err == error.UnrepresentableDyadic) {
                s.skipped_domain += 1;
            } else {
                s.rejected_incumbent += 1;
            }
        }
        return err;
    };
    noteRational(stats, z_u);
    const zu_bounds = z_u.bounds() catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_float += 1;
        }
        return err;
    };

    const dual_ok = dual_copy.verify(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };
    if (!dual_ok) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidDualBound;
    }

    const n = source.variables.items.len;

    const t_lo = g.alloc(f64, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(t_lo);

    const t_hi = g.alloc(f64, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(t_hi);

    for (source.variables.items, t_lo, t_hi) |mv, *lo, *hi| {
        lo.* = mv.lower;
        hi.* = mv.upper;
    }

    const z_d = dual_copy.exact_bound;
    noteRational(stats, z_d);

    var status: Status = .unchanged;
    var cutoff_var: ?usize = null;
    var changed_bounds: usize = 0;
    var newly_fixed: usize = 0;

    if (rationalLess(z_u, z_d)) {
        status = .cutoff;
    } else {
        const gap = z_u.sub(z_d) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        noteRational(stats, gap);

        var_loop: for (source.variables.items, dual_copy.rc, 0..) |mv, rc_j, j| {
            if (budgetExceeded(options, start)) {
                if (stats) |s| s.stopped_budget += 1;
                break :var_loop;
            }
            if (mv.kind == .continuous) continue;
            noteRational(stats, rc_j);

            const dom = effectiveIntDomain(mv) catch {
                if (stats) |s| s.skipped_domain += 1;
                continue;
            };
            if (dom.empty) {
                status = .cutoff;
                cutoff_var = j;
                break :var_loop;
            }
            if (rc_j.isZero()) continue;

            if (rc_j.num > 0) {
                if (!std.math.isFinite(mv.lower)) continue;
                const l_dual = R.fromF64(mv.lower) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const step = gap.div(rc_j) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const raw_hi = l_dual.add(step) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const u_cand = rp.floorInt(raw_hi) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                noteRational(stats, u_cand);

                if (dom.has_lo and rationalLess(u_cand, dom.lo)) {
                    status = .cutoff;
                    cutoff_var = j;
                    break :var_loop;
                }
                if (!dom.has_hi or rationalLess(u_cand, dom.hi)) {
                    const u_f64 = u_cand.toF64Exact() catch {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    };
                    const rt = R.fromF64(u_f64) catch {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    };
                    if (!(rt.eql(u_cand) catch false)) {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    }
                    if (u_f64 < t_hi[j]) {
                        t_hi[j] = u_f64;
                        if (mv.kind == .binary and u_f64 == 0 and t_lo[j] < 0) {
                            t_lo[j] = 0;
                        }
                    }
                }
            } else {
                // rc_j.num < 0
                if (!std.math.isFinite(mv.upper)) continue;
                const u_dual = R.fromF64(mv.upper) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const neg_rc = rc_j.neg() catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const step = gap.div(neg_rc) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const raw_lo = u_dual.sub(step) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                const l_cand = rp.ceilInt(raw_lo) catch {
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                };
                noteRational(stats, l_cand);

                if (dom.has_hi and rationalLess(dom.hi, l_cand)) {
                    status = .cutoff;
                    cutoff_var = j;
                    break :var_loop;
                }
                if (!dom.has_lo or rationalLess(dom.lo, l_cand)) {
                    const l_f64 = l_cand.toF64Exact() catch {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    };
                    const rt = R.fromF64(l_f64) catch {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    };
                    if (!(rt.eql(l_cand) catch false)) {
                        if (stats) |s| s.skipped_float += 1;
                        continue;
                    }
                    if (l_f64 > t_lo[j]) {
                        t_lo[j] = l_f64;
                        if (mv.kind == .binary and l_f64 == 1 and t_hi[j] > 1) {
                            t_hi[j] = 1;
                        }
                    }
                }
            }
        }

        if (status == .cutoff) {
            // Reset any partial bound updates so `.cutoff` proof leaves bounds untouched.
            for (source.variables.items, t_lo, t_hi) |mv, *lo, *hi| {
                lo.* = mv.lower;
                hi.* = mv.upper;
            }
        } else {
            for (source.variables.items, t_lo, t_hi) |mv, lo, hi| {
                if (lo > mv.lower) changed_bounds += 1;
                if (hi < mv.upper) changed_bounds += 1;
                if (mv.lower < mv.upper and lo == hi) newly_fixed += 1;
            }
            status = if (changed_bounds > 0) .tightened else .unchanged;
        }
    }

    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    const verify_start = stamp(options);
    var proof = RcFixProof{
        .allocator = g,
        .source = source,
        .incumbent_source = inc_source,
        .dual = dual_copy,
        .x_incumbent = x_copy,
        .incumbent_exact_obj = z_u,
        .incumbent_obj = zu_bounds.upper,
        .incumbent_lower_bound = zu_bounds.lower,
        .tightened_lower = t_lo,
        .tightened_upper = t_hi,
        .status = status,
        .tightened_bounds = changed_bounds,
        .fixed_variables = newly_fixed,
        .cutoff_variable = cutoff_var,
    };
    source_owned = false;
    inc_owned = false;
    dual_owned = false;
    slices_owned = false;
    errdefer proof.deinit();

    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
    if (!ok) return error.InvalidRcFixProof;

    var same_inc_vec = proof.x_incumbent.len == x_incumbent.len;
    if (same_inc_vec) {
        for (proof.x_incumbent, x_incumbent) |a, b| {
            if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(b))) {
                same_inc_vec = false;
                break;
            }
        }
    }
    if (GuardedClock.upstreamMutated(options.clock) or !proof.matches(m) or !sameModel(&proof.incumbent_source, incumbent_model) or !same_inc_vec or !sameModel(&proof.dual.source, &dual.source)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (stats) |s| {
        s.certified += 1;
        if (status == .tightened) s.tightened_calls += 1;
        if (status == .cutoff) s.cutoff_calls += 1;
        s.tightened_bounds += changed_bounds;
        s.fixed_variables += newly_fixed;
    }
    return proof;
}

/// Standalone reduced-cost fixing on `m` where `x_incumbent` is feasible for `m` itself.
pub fn derive(
    g: Allocator,
    m: *const model.Model,
    dual: *const rd.DualBound,
    x_incumbent: []const f64,
    options: Options,
    stats: ?*Stats,
) !RcFixProof {
    return deriveSubtree(g, m, m, dual, x_incumbent, options, stats);
}

/// Certify an exact `DualBound` from `lp` on `m` and derive a verified `RcFixProof`
/// against `x_incumbent` on `incumbent_model`.
pub fn deriveSubtreeFromLp(
    g: Allocator,
    m: *const model.Model,
    incumbent_model: *const model.Model,
    lp: *const model.LpSolution,
    x_incumbent: []const f64,
    options: Options,
    stats: ?*Stats,
    dual_stats: ?*rd.Stats,
) !RcFixProof {
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    var snap_m = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer snap_m.deinit();

    var snap_inc = incumbent_model.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer snap_inc.deinit();

    var dual_opts = options.dual_options;
    if (dual_opts.clock == null) {
        if (options.clock) |c| {
            dual_opts.clock = .{ .context = c.context, .now = c.now };
        }
    }

    var dual = rd.certifyLp(g, &snap_m, lp, dual_opts, dual_stats) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.skipped_domain += 1;
        }
        return err;
    };
    defer dual.deinit();

    var proof = try deriveSubtree(g, &snap_m, &snap_inc, &dual, x_incumbent, options, stats);
    errdefer proof.deinit();

    _ = stamp(options);
    if (GuardedClock.upstreamMutated(options.clock) or !sameModel(&snap_m, m) or !sameModel(&snap_inc, incumbent_model)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    return proof;
}

/// Standalone convenience wrapper certifying `DualBound` from `lp` on `m` and
/// deriving `RcFixProof` against `x_incumbent` on `m`.
pub fn deriveFromLp(
    g: Allocator,
    m: *const model.Model,
    lp: *const model.LpSolution,
    x_incumbent: []const f64,
    options: Options,
    stats: ?*Stats,
    dual_stats: ?*rd.Stats,
) !RcFixProof {
    return deriveSubtreeFromLp(g, m, m, lp, x_incumbent, options, stats, dual_stats);
}

/// OOM-atomic in-place reduced-cost bound tightening on `m` from a certified `DualBound`:
/// mutates `m.variables` ONLY after `derive` + independent `RcFixProof.verify` AND
/// post-callback `sameModel` checks succeed (`status == .tightened`).
/// On OOM, `error.SourceMutated`, `.unchanged`, or `.cutoff`, `m` is 100% untouched.
pub fn tightenInPlace(
    m: *model.Model,
    dual: *const rd.DualBound,
    x_incumbent: []const f64,
    options: Options,
    stats: ?*Stats,
) !Status {
    var proof = try derive(m.allocator, m, dual, x_incumbent, options, stats);
    defer proof.deinit();
    if (!proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (proof.status == .tightened) {
        for (m.variables.items, proof.tightened_lower, proof.tightened_upper) |*v, lo, hi| {
            v.lower = lo;
            v.upper = hi;
        }
    }
    return proof.status;
}
