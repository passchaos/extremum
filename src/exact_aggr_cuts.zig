//! Checked exact-rational 2-row Aggregated Mixed-Integer Rounding (MIR / c-MIR)
//! cut separation and independent proof verification (`extremum.exact_aggr_cuts`).
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Selects two distinct source constraints `(row_1, sign_1)` and `(row_2, sign_2)`
//!   with finite bounds and strictly positive primitive exact integer multipliers
//!   `mult_1 > 0, mult_2 > 0, gcd(mult_1, mult_2) == 1` (targeting cancellation of
//!   active/free continuous or auxiliary slack variables around fractional integer
//!   variables, plus tight `(1, 1)` shared-integer aggregations):
//!       `sum_j (mult_1 * a1_j + mult_2 * a2_j) x_j <= mult_1 * b1 + mult_2 * b2`
//! - Because canceled variables vanish identically over `Q` (`agg_a[t] == 0`), even
//!   free `(-inf, +inf)` continuous variables can be eliminated cleanly before MIR!
//! - Applies exact bound shifting (`y_j = x_j - eff_lo_j >= 0` or `eff_hi_j - x_j >= 0`)
//!   with inward integer/binary domain tightening, followed by exact c-MIR / MIR
//!   rounding over positive rational divisors `delta > 0`, un-shifting to original
//!   coordinates, and primitive exact integer scaling (`gcd == 1`) with lossless
//!   binary64 storage & canonical shift verification (zero dropped tiny terms!).
//! - Every admitted cut carries a self-contained `AggrMirProof` independently
//!   verified in checked exact arithmetic on the ORIGINAL unrelaxed MILP!
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const rp = @import("rational_presolve.zig");
const clock_guard = @import("clock_guard.zig");
const ObserverLatch = clock_guard.ObserverLatch;
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must not mutate models or LP vectors; transient
/// value-level mutations during callbacks are caught by a sticky `ClockGuard`
/// and fail closed (`error.SourceMutated` or atomic zero-cut rollback).
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const RowSign = enum {
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const BoundShift = enum {
    /// Variable has zero aggregated coefficient (`agg_a[j] == 0`).
    none,
    /// Shifted to finite lower bound: `y_j = x_j - eff_lo_j >= 0`.
    lower,
    /// Complemented at finite upper bound: `y_j = eff_hi_j - x_j >= 0`.
    upper,
};

pub const Options = struct {
    /// Enable c-MIR divisor scaling over distinct positive `|d_k|` of active integer/binary variables.
    cmir: bool = true,
    /// Maximum number of distinct non-unit c-MIR divisors tested per shift policy.
    max_divisors: usize = 8,
    /// Maximum positive integer multiplier magnitude (`1 <= mult_1, mult_2 <= max_multiplier`).
    max_multiplier: u128 = 64,
    /// Skip ultra-dense pivot columns appearing in more than `max_col_degree` oriented rows.
    max_col_degree: usize = 32,
    /// Maximum number of candidate 2-row pairs evaluated per separation round.
    max_pairs: usize = 256,
    max_cuts_per_round: usize = 8,
    max_total_cuts: usize = 64,
    /// Optional cap on primitive integer `|int_coeffs[j]|` and `|int_rhs|` (`null` = any exact binary64 integer).
    max_coeff_mag: ?u128 = null,
    /// Default primitive integer magnitude cap applied by `separate` when `max_coeff_mag == null`.
    max_separate_coeff: u128 = 1 << 16,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    rounds: usize = 0,
    node_rounds: usize = 0,
    node_admitted: usize = 0,
    stopped_budget: usize = 0,
    pairs_scanned: usize = 0,
    cancel_pairs_tried: usize = 0,
    unit_pairs_tried: usize = 0,
    divisors_tried: usize = 0,
    compiled: usize = 0,
    admitted: usize = 0,
    no_violation: usize = 0,
    integer_rhs: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    rejected_source: usize = 0,
    max_mult_bits: usize = 0,
    max_scale_bits: usize = 0,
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

fn bitsEq(a: f64, b: f64) bool {
    return @as(u64, @bitCast(a)) == @as(u64, @bitCast(b));
}

fn sameModelExact(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        !bitsEq(a.objective_offset, b.objective_offset) or
        a.objective_sense != b.objective_sense or
        a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or
        a.cones.items.len != 0 or b.cones.items.len != 0)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |x, y| {
        if (!bitsEq(x.lower, y.lower) or !bitsEq(x.upper, y.upper) or !bitsEq(x.cost, y.cost) or x.kind != y.kind) {
            return false;
        }
    }
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (!bitsEq(x.lower, y.lower) or !bitsEq(x.upper, y.upper) or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| {
            if (u.variable != v.variable or !bitsEq(u.coefficient, v.coefficient)) return false;
        }
    }
    return true;
}

fn sameSliceBits(a: []const f64, b: []const f64) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (!bitsEq(u, v)) return false;
    }
    return true;
}

const ClockGuard = struct {
    orig_snap: *const model.Model,
    orig_live: *const model.Model,
    target_snap: ?*const model.Model = null,
    target_live: ?*const model.Model = null,
    lp_source: ?*const model.Model = null,
    x_snap: []const f64,
    x_live: []const f64,
    inner: ?Clock,
    mutated: bool = false,
    observer: ObserverLatch = .{},

    fn latch(g: *ClockGuard) void {
        if (g.mutated) return;
        if (!sameModelExact(g.orig_snap, g.orig_live) or !sameSliceBits(g.x_snap, g.x_live)) {
            g.mutated = true;
            return;
        }
        if (g.target_snap) |ts| {
            if (g.target_live) |tl| {
                if (!sameModelExact(ts, tl)) {
                    g.mutated = true;
                    return;
                }
            }
            if (g.lp_source) |ls| {
                if (!sameModelExact(ts, ls)) {
                    g.mutated = true;
                    return;
                }
            }
        }
    }

    fn check(g: *ClockGuard) bool {
        g.observer.sync();
        g.mutated = g.mutated or g.observer.mutated;
        g.latch();
        if (g.mutated) g.observer.rejectSource();
        return !g.mutated;
    }

    fn validate(ctx: *anyopaque) bool {
        const g: *ClockGuard = @ptrCast(@alignCast(ctx));
        return g.check();
    }
};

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

fn rationalLessEq(a: R, b: R) bool {
    return !rationalLess(b, a);
}

fn lcmPos(a: i128, b: i128) !i128 {
    if (a <= 0 or b <= 0) return error.InvalidRational;
    const ua: u128 = @intCast(a);
    const ub: u128 = @intCast(b);
    const g_val: i128 = @intCast(std.math.gcd(ua, ub));
    return std.math.mul(i128, @divExact(a, g_val), b);
}

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.NonFinite;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost)) return error.NonFinite;
        if (std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == model.inf or v.upper == -model.inf) {
            return error.InvalidBounds;
        }
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf) {
            return error.InvalidBounds;
        }
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

const EffectiveVarBounds = struct {
    has_lo: bool,
    lo: R,
    lo_f64: f64,
    has_hi: bool,
    hi: R,
    hi_f64: f64,
};

fn effectiveVarBounds(v: model.Variable) !EffectiveVarBounds {
    if (v.kind == .continuous) {
        const has_lo = std.math.isFinite(v.lower);
        const has_hi = std.math.isFinite(v.upper);
        const lo = if (has_lo) try R.fromF64(v.lower) else R.zero;
        const hi = if (has_hi) try R.fromF64(v.upper) else R.zero;
        if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
        return .{
            .has_lo = has_lo,
            .lo = lo,
            .lo_f64 = v.lower,
            .has_hi = has_hi,
            .hi = hi,
            .hi_f64 = v.upper,
        };
    }

    var has_lo = std.math.isFinite(v.lower);
    var lo = if (has_lo) try rp.ceilInt(try R.fromF64(v.lower)) else R.zero;
    var lo_f64 = if (has_lo) @ceil(v.lower) else -model.inf;

    var has_hi = std.math.isFinite(v.upper);
    var hi = if (has_hi) try rp.floorInt(try R.fromF64(v.upper)) else R.zero;
    var hi_f64 = if (has_hi) @floor(v.upper) else model.inf;

    if (v.kind == .binary) {
        if (!has_lo or rationalLess(lo, R.zero)) {
            has_lo = true;
            lo = R.zero;
            lo_f64 = 0.0;
        }
        if (!has_hi or rationalLess(R.one, hi)) {
            has_hi = true;
            hi = R.one;
            hi_f64 = 1.0;
        }
    }
    if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
    return .{
        .has_lo = has_lo,
        .lo = lo,
        .lo_f64 = lo_f64,
        .has_hi = has_hi,
        .hi = hi,
        .hi_f64 = hi_f64,
    };
}

/// Self-contained certificate of an exact-rational 2-row aggregated MIR / c-MIR cut
/// `sum_{t in terms} t.coefficient * x_{t.variable} <= rhs`.
pub const AggrMirProof = struct {
    allocator: Allocator,
    source: model.Model,
    row_1: usize,
    sign_1: RowSign,
    mult_1: i128,
    row_2: usize,
    sign_2: RowSign,
    mult_2: i128,
    canceled_var: ?usize = null,
    shifts: []BoundShift,
    divisor: R,
    mir_coeffs: []R,
    mir_rhs: R,
    source_coeffs: []R,
    source_rhs: R,
    scale: R,
    int_coeffs: []i128,
    int_rhs: i128,
    terms: []model.Term,
    rhs: f64,
    lcm_bits: usize = 0,

    pub fn deinit(p: *AggrMirProof) void {
        p.source.deinit();
        p.allocator.free(p.shifts);
        p.allocator.free(p.mir_coeffs);
        p.allocator.free(p.source_coeffs);
        p.allocator.free(p.int_coeffs);
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const AggrMirProof, m: *const model.Model) bool {
        return sameModelExact(&p.source, m);
    }

    /// Independently re-verifies in checked exact arithmetic (`Rational` / `i128` / `i256`):
    /// 1. `source` bit-matches `m` and is a valid linear model;
    /// 2. `row_1 != row_2` are valid rows of `m`, `(row_1, sign_1)` and `(row_2, sign_2)`
    ///    have finite bounds, and `mult_1 > 0, mult_2 > 0, gcd(mult_1, mult_2) == 1`;
    /// 3. Exact aggregation `agg_a = mult_1 * a1 + mult_2 * a2`, `agg_b = mult_1 * b1 + mult_2 * b2`
    ///    succeeds without overflow (and if `canceled_var` is set, verifies both rows had nonzero
    ///    entries on `canceled_var` and `agg_a[canceled_var] == 0`);
    /// 4. `shifts` validly maps every active nonzero `agg_a[j] != 0` to a finite effective bound
    ///    of `m`, maps every zero `agg_a[j] == 0` to `.none`, and includes at least one active
    ///    integer/binary variable;
    /// 5. Exact c-MIR / MIR rounding with `divisor > 0` (`0 < f_0 < 1`, `mir_rhs == floor(beta)`)
    ///    reproduces every `mir_coeffs[j]`, un-shifting reproduces `source_coeffs` / `source_rhs`,
    ///    `scale > 0` produces primitive (`gcd == 1`) integers `(int_coeffs, int_rhs)`, and
    ///    `terms` / `rhs` store every nonzero term losslessly in binary64 (plus exact canonical
    ///    shift representability when all variable lower bounds are finite).
    pub fn verify(p: *const AggrMirProof, m: *const model.Model) !bool {
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        const nrows = m.constraints.items.len;
        if (n == 0 or nrows < 2) return false;
        if (p.row_1 >= nrows or p.row_2 >= nrows or p.row_1 == p.row_2) return false;
        if (p.mult_1 <= 0 or p.mult_2 <= 0) return false;
        const um1 = magnitude(p.mult_1) catch return false;
        const um2 = magnitude(p.mult_2) catch return false;
        if (std.math.gcd(um1, um2) != 1) return false;

        if (p.shifts.len != n or p.mir_coeffs.len != n or p.source_coeffs.len != n or p.int_coeffs.len != n) return false;
        if (!p.divisor.valid() or p.divisor.num <= 0) return false;
        if (!p.scale.valid() or p.scale.num <= 0) return false;
        if (!p.mir_rhs.valid() or p.mir_rhs.den != 1 or !p.source_rhs.valid()) return false;

        const r1 = m.constraints.items[p.row_1];
        const r2 = m.constraints.items[p.row_2];
        const raw_b1 = if (p.sign_1 == .upper) r1.upper else r1.lower;
        const raw_b2 = if (p.sign_2 == .upper) r2.upper else r2.lower;
        if (!std.math.isFinite(raw_b1) or !std.math.isFinite(raw_b2)) return false;

        var b1 = R.fromF64(raw_b1) catch return false;
        if (p.sign_1 == .lower) b1 = b1.neg() catch return false;
        var b2 = R.fromF64(raw_b2) catch return false;
        if (p.sign_2 == .lower) b2 = b2.neg() catch return false;

        const w1 = R.init(p.mult_1, 1) catch return false;
        const w2 = R.init(p.mult_2, 1) catch return false;
        const agg_b = (w1.mul(b1) catch return false).add(w2.mul(b2) catch return false) catch return false;

        var a1_stack: [64]R = undefined;
        var a1_heap: ?[]R = null;
        defer if (a1_heap) |h| p.allocator.free(h);
        const a1: []R = if (n <= a1_stack.len) a1_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            a1_heap = s;
            break :blk s;
        };
        @memset(a1, R.zero);

        var a2_stack: [64]R = undefined;
        var a2_heap: ?[]R = null;
        defer if (a2_heap) |h| p.allocator.free(h);
        const a2: []R = if (n <= a2_stack.len) a2_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            a2_heap = s;
            break :blk s;
        };
        @memset(a2, R.zero);

        var agg_stack: [64]R = undefined;
        var agg_heap: ?[]R = null;
        defer if (agg_heap) |h| p.allocator.free(h);
        const agg_a: []R = if (n <= agg_stack.len) agg_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            agg_heap = s;
            break :blk s;
        };

        var bnd_stack: [64]R = undefined;
        var bnd_heap: ?[]R = null;
        defer if (bnd_heap) |h| p.allocator.free(h);
        const shift_bnd: []R = if (n <= bnd_stack.len) bnd_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            bnd_heap = s;
            break :blk s;
        };
        @memset(shift_bnd, R.zero);

        for (r1.terms) |t| {
            if (t.variable >= n) return false;
            var coeff = R.fromF64(t.coefficient) catch return false;
            if (p.sign_1 == .lower) coeff = coeff.neg() catch return false;
            a1[t.variable] = a1[t.variable].add(coeff) catch return false;
        }
        for (r2.terms) |t| {
            if (t.variable >= n) return false;
            var coeff = R.fromF64(t.coefficient) catch return false;
            if (p.sign_2 == .lower) coeff = coeff.neg() catch return false;
            a2[t.variable] = a2[t.variable].add(coeff) catch return false;
        }

        for (0..n) |j| {
            const t1 = w1.mul(a1[j]) catch return false;
            const t2 = w2.mul(a2[j]) catch return false;
            agg_a[j] = t1.add(t2) catch return false;
        }

        if (p.canceled_var) |cv| {
            if (cv >= n) return false;
            if (a1[cv].isZero() or a2[cv].isZero() or !agg_a[cv].isZero()) return false;
        }

        var b_tilde = agg_b;
        var has_active_int = false;
        for (0..n) |j| {
            const aj = agg_a[j];
            const sh = p.shifts[j];
            if (aj.isZero()) {
                if (sh != .none) return false;
                continue;
            }
            const mv = m.variables.items[j];
            const eb = effectiveVarBounds(mv) catch return false;
            switch (sh) {
                .none => return false,
                .lower => {
                    if (!eb.has_lo) return false;
                    shift_bnd[j] = eb.lo;
                    b_tilde = b_tilde.sub(aj.mul(eb.lo) catch return false) catch return false;
                },
                .upper => {
                    if (!eb.has_hi) return false;
                    shift_bnd[j] = eb.hi;
                    b_tilde = b_tilde.sub(aj.mul(eb.hi) catch return false) catch return false;
                },
            }
            if (mv.kind != .continuous) has_active_int = true;
        }
        if (!has_active_int) return false;

        const beta = b_tilde.div(p.divisor) catch return false;
        const b_floor = rp.floorInt(beta) catch return false;
        const f_0 = beta.sub(b_floor) catch return false;
        if (f_0.num <= 0 or !rationalLess(f_0, R.one)) return false;
        if (!(p.mir_rhs.eql(b_floor) catch return false)) return false;
        const one_minus_f0 = R.one.sub(f_0) catch return false;

        var exp_src_rhs = b_floor;
        for (0..n) |j| {
            const aj = agg_a[j];
            const sh = p.shifts[j];
            const mv = m.variables.items[j];
            var exp_mir = R.zero;
            if (!aj.isZero()) {
                const dj = if (sh == .lower) aj else (aj.neg() catch return false);
                const alpha_j = dj.div(p.divisor) catch return false;
                if (mv.kind != .continuous) {
                    const a_fl = rp.floorInt(alpha_j) catch return false;
                    const f_j = alpha_j.sub(a_fl) catch return false;
                    if (rationalLessEq(f_j, f_0)) {
                        exp_mir = a_fl;
                    } else {
                        const num_diff = f_j.sub(f_0) catch return false;
                        exp_mir = a_fl.add(num_diff.div(one_minus_f0) catch return false) catch return false;
                    }
                } else {
                    exp_mir = if (alpha_j.num >= 0) R.zero else (alpha_j.div(one_minus_f0) catch return false);
                }
            }
            if (!p.mir_coeffs[j].valid() or !(p.mir_coeffs[j].eql(exp_mir) catch return false)) return false;

            var exp_src = R.zero;
            switch (sh) {
                .none => {},
                .lower => {
                    exp_src = exp_mir;
                    if (!exp_mir.isZero() and !shift_bnd[j].isZero()) {
                        exp_src_rhs = exp_src_rhs.add(exp_mir.mul(shift_bnd[j]) catch return false) catch return false;
                    }
                },
                .upper => {
                    exp_src = exp_mir.neg() catch return false;
                    if (!exp_mir.isZero() and !shift_bnd[j].isZero()) {
                        exp_src_rhs = exp_src_rhs.sub(exp_mir.mul(shift_bnd[j]) catch return false) catch return false;
                    }
                },
            }
            if (!p.source_coeffs[j].valid() or !(p.source_coeffs[j].eql(exp_src) catch return false)) return false;
        }
        if (!(p.source_rhs.eql(exp_src_rhs) catch return false)) return false;

        // Verify positive rational `scale` maps `(source_coeffs, source_rhs)` to primitive `(int_coeffs, int_rhs)`.
        const int_rhs_q = R.init(p.int_rhs, 1) catch return false;
        if (!((p.source_rhs.mul(p.scale) catch return false).eql(int_rhs_q) catch return false)) return false;

        var div_gcd: u128 = magnitude(p.int_rhs) catch return false;
        var any_nonzero = false;
        for (0..n) |j| {
            const int_j_q = R.init(p.int_coeffs[j], 1) catch return false;
            if (!((p.source_coeffs[j].mul(p.scale) catch return false).eql(int_j_q) catch return false)) return false;
            const mag = magnitude(p.int_coeffs[j]) catch return false;
            if (mag != 0) {
                any_nonzero = true;
                div_gcd = if (div_gcd == 0) mag else std.math.gcd(div_gcd, mag);
            }
        }
        if (!any_nonzero or div_gcd != 1) return false;

        // Verify lossless binary64 storage of `terms` and `rhs` with zero dropped coefficients.
        if (!std.math.isFinite(p.rhs)) return false;
        const rhs_rt = R.fromF64(p.rhs) catch return false;
        if (!(rhs_rt.eql(int_rhs_q) catch return false)) return false;

        var cursor: usize = 0;
        for (p.int_coeffs, 0..) |ic, j| if (ic != 0) {
            if (cursor >= p.terms.len or p.terms[cursor].variable != j) return false;
            const cf = p.terms[cursor].coefficient;
            if (!std.math.isFinite(cf)) return false;
            const cf_rt = R.fromF64(cf) catch return false;
            const ic_q = R.init(ic, 1) catch return false;
            if (!(cf_rt.eql(ic_q) catch return false)) return false;
            cursor += 1;
        };
        if (cursor != p.terms.len or p.terms.len == 0) return false;

        // Verify exact canonical shift representability when all model lower bounds are finite.
        var all_finite_lo = true;
        for (m.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
            all_finite_lo = false;
            break;
        };
        if (all_finite_lo) {
            var shifted = cert.Sum{};
            shifted.add(p.rhs, 1);
            for (p.terms) |t| shifted.add(-t.coefficient, m.variables.items[t.variable].lower);
            if (shifted.exactValue() == null) return false;
        }
        return true;
    }
};

const CandidateResult = struct {
    proof: AggrMirProof,
    efficacy: f64,
};

fn buildCandidate(
    g: Allocator,
    src_snap: *const model.Model,
    row_1: usize,
    sign_1: RowSign,
    mult_1: i128,
    row_2: usize,
    sign_2: RowSign,
    mult_2: i128,
    canceled_var: ?usize,
    agg_a: []const R,
    shifts: []const BoundShift,
    shift_bnd: []const R,
    b_tilde: R,
    divisor: R,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !CandidateResult {
    const n = src_snap.variables.items.len;
    if (!divisor.valid() or divisor.num <= 0) return error.InvalidDivisor;

    const beta = try b_tilde.div(divisor);
    noteRational(stats, beta);
    const b_floor = try rp.floorInt(beta);
    const f_0 = try beta.sub(b_floor);
    if (f_0.num <= 0 or !rationalLess(f_0, R.one)) {
        if (stats) |s| s.integer_rhs += 1;
        return error.IntegerRhs;
    }
    const one_minus_f0 = try R.one.sub(f_0);

    const mir_coeffs = try g.alloc(R, n);
    var mc_owned = true;
    defer if (mc_owned) g.free(mir_coeffs);

    const source_coeffs = try g.alloc(R, n);
    var sc_owned = true;
    defer if (sc_owned) g.free(source_coeffs);

    var src_rhs = b_floor;
    var common_den: i128 = 1;

    for (0..n) |j| {
        const aj = agg_a[j];
        const sh = shifts[j];
        const mv = src_snap.variables.items[j];
        var mc = R.zero;
        if (!aj.isZero()) {
            const dj = if (sh == .lower) aj else try aj.neg();
            const alpha_j = try dj.div(divisor);
            if (mv.kind != .continuous) {
                const a_fl = try rp.floorInt(alpha_j);
                const f_j = try alpha_j.sub(a_fl);
                if (rationalLessEq(f_j, f_0)) {
                    mc = a_fl;
                } else {
                    const num_diff = try f_j.sub(f_0);
                    mc = try a_fl.add(try num_diff.div(one_minus_f0));
                }
            } else {
                mc = if (alpha_j.num >= 0) R.zero else try alpha_j.div(one_minus_f0);
            }
        }
        mir_coeffs[j] = mc;
        noteRational(stats, mc);

        var sc = R.zero;
        switch (sh) {
            .none => {},
            .lower => {
                sc = mc;
                if (!mc.isZero() and !shift_bnd[j].isZero()) {
                    src_rhs = try src_rhs.add(try mc.mul(shift_bnd[j]));
                }
            },
            .upper => {
                sc = try mc.neg();
                if (!mc.isZero() and !shift_bnd[j].isZero()) {
                    src_rhs = try src_rhs.sub(try mc.mul(shift_bnd[j]));
                }
            },
        }
        source_coeffs[j] = sc;
        noteRational(stats, sc);
        if (!sc.isZero()) {
            common_den = try lcmPos(common_den, sc.den);
        }
    }
    noteRational(stats, src_rhs);
    common_den = try lcmPos(common_den, src_rhs.den);
    const lcm_bits = bitWidth(try magnitude(common_den));

    const int_coeffs = try g.alloc(i128, n);
    var ic_owned = true;
    defer if (ic_owned) g.free(int_coeffs);

    const common_q = try R.init(common_den, 1);
    const scaled_rhs_q = try src_rhs.mul(common_q);
    if (scaled_rhs_q.den != 1) return error.InvalidRational;
    var scaled_rhs = scaled_rhs_q.num;

    var g_all: u128 = try magnitude(scaled_rhs);
    var nnz: usize = 0;
    for (0..n) |j| {
        const sq = try source_coeffs[j].mul(common_q);
        if (sq.den != 1) return error.InvalidRational;
        int_coeffs[j] = sq.num;
        const mag = try magnitude(sq.num);
        if (mag != 0) {
            nnz += 1;
            g_all = if (g_all == 0) mag else std.math.gcd(g_all, mag);
        }
    }
    if (nnz == 0 or g_all == 0) return error.ZeroCut;
    const g_i128: i128 = @intCast(g_all);
    scaled_rhs = @divExact(scaled_rhs, g_i128);
    for (int_coeffs) |*ic| ic.* = @divExact(ic.*, g_i128);
    const scale = try R.init(common_den, g_i128);
    if (stats) |s| s.max_scale_bits = @max(s.max_scale_bits, bitWidth(try magnitude(scale.num)));

    if (options.max_coeff_mag) |cap| {
        if ((try magnitude(scaled_rhs)) > cap) return error.InexactConversion;
        for (int_coeffs) |ic| {
            if ((try magnitude(ic)) > cap) return error.InexactConversion;
        }
    }

    const rhs_f64 = try (try R.init(scaled_rhs, 1)).toF64Exact();
    if (!std.math.isFinite(rhs_f64)) return error.InexactConversion;

    const terms = try g.alloc(model.Term, nnz);
    var terms_owned = true;
    defer if (terms_owned) g.free(terms);

    var cursor: usize = 0;
    var norm_sq: f64 = 0.0;
    for (int_coeffs, 0..) |ic, j| if (ic != 0) {
        const cf = try (try R.init(ic, 1)).toF64Exact();
        if (!std.math.isFinite(cf)) return error.InexactConversion;
        terms[cursor] = .{ .variable = j, .coefficient = cf };
        cursor += 1;
        norm_sq += cf * cf;
    };
    if (!std.math.isFinite(norm_sq) or !(norm_sq > 0.0)) return error.InexactConversion;

    // Exact canonical shift representability when all model lower bounds are finite.
    var all_finite_lo = true;
    for (src_snap.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
        all_finite_lo = false;
        break;
    };
    if (all_finite_lo) {
        var shifted = cert.Sum{};
        shifted.add(rhs_f64, 1);
        for (terms) |t| shifted.add(-t.coefficient, src_snap.variables.items[t.variable].lower);
        if (shifted.exactValue() == null) return error.InexactConversion;
    }

    // Strict LP violation at `x_lp` via exact 4352-bit `cert.Sum`.
    var viol_sum = cert.Sum{};
    viol_sum.add(-rhs_f64, 1.0);
    for (terms) |t| viol_sum.add(t.coefficient, x_lp[t.variable]);
    if (!viol_sum.valid) return error.Overflow;
    const viol = viol_sum.value() orelse return error.Overflow;
    const norm = @sqrt(norm_sq);
    if (!std.math.isFinite(viol) or !std.math.isFinite(norm) or !(norm > 0.0) or viol <= 1e-6 * (1.0 + @abs(rhs_f64))) {
        if (stats) |s| s.no_violation += 1;
        return error.NoViolation;
    }
    const efficacy = viol / norm;
    if (!std.math.isFinite(efficacy) or !(efficacy > 0.0)) return error.NoViolation;

    const shifts_copy = try g.dupe(BoundShift, shifts);
    var sh_owned = true;
    defer if (sh_owned) g.free(shifts_copy);

    var src_clone = try src_snap.clone(g);
    var src_owned = true;
    defer if (src_owned) src_clone.deinit();

    // Transfer ownership atomically right before returning.
    mc_owned = false;
    sc_owned = false;
    ic_owned = false;
    terms_owned = false;
    sh_owned = false;
    src_owned = false;

    return .{
        .proof = .{
            .allocator = g,
            .source = src_clone,
            .row_1 = row_1,
            .sign_1 = sign_1,
            .mult_1 = mult_1,
            .row_2 = row_2,
            .sign_2 = sign_2,
            .mult_2 = mult_2,
            .canceled_var = canceled_var,
            .shifts = shifts_copy,
            .divisor = divisor,
            .mir_coeffs = mir_coeffs,
            .mir_rhs = b_floor,
            .source_coeffs = source_coeffs,
            .source_rhs = src_rhs,
            .scale = scale,
            .int_coeffs = int_coeffs,
            .int_rhs = scaled_rhs,
            .terms = terms,
            .rhs = rhs_f64,
            .lcm_bits = lcm_bits,
        },
        .efficacy = efficacy,
    };
}

/// Derives and independently verifies the strongest exact-rational 2-row aggregated MIR / c-MIR
/// cut from `(row_1, sign_1)` and `(row_2, sign_2)` with positive primitive exact integer
/// multipliers `(mult_1, mult_2)` at fractional LP point `x_lp`.
pub fn derivePair(
    g: Allocator,
    m: *const model.Model,
    row_1: usize,
    sign_1: RowSign,
    row_2: usize,
    sign_2: RowSign,
    mult_1: i128,
    mult_2: i128,
    canceled_var: ?usize,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !AggrMirProof {
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    var src_snap = try m.clone(g);
    defer src_snap.deinit();

    const x_snap = try g.dupe(f64, x_lp);
    defer g.free(x_snap);
    // Reject unsupported models before the LP-only source validator runs.
    try validateLinearModel(&src_snap);

    const upstream_parent = if (options.clock) |c| GuardedClock.upstream(c) else null;
    var guard = ClockGuard{
        .orig_snap = &src_snap,
        .orig_live = m,
        .x_snap = x_snap,
        .x_live = x_lp,
        .inner = options.clock,
        .observer = ObserverLatch.linkShared(upstream_parent, options.max_time_ns),
    };
    errdefer guard.observer.stop();
    var wrapped = GuardedClock{
        .inner = if (options.clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &guard.observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    var g_opts = options;
    if (options.clock != null) {
        g_opts.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    }

    const derive_start = stamp(g_opts);
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }

    const n = src_snap.variables.items.len;
    const nrows = src_snap.constraints.items.len;
    if (n == 0 or nrows < 2 or x_snap.len != n) return error.DimensionMismatch;
    if (row_1 >= nrows or row_2 >= nrows or row_1 == row_2) return error.InvalidRowPair;
    if (mult_1 <= 0 or mult_2 <= 0) return error.InvalidMultipliers;
    const um1 = try magnitude(mult_1);
    const um2 = try magnitude(mult_2);
    if (std.math.gcd(um1, um2) != 1) return error.InvalidMultipliers;
    for (x_snap) |v| if (!std.math.isFinite(v)) return error.NonFinite;

    if (stats) |s| {
        s.pairs_scanned += 1;
        s.max_mult_bits = @max(s.max_mult_bits, @max(bitWidth(um1), bitWidth(um2)));
    }

    const r1 = src_snap.constraints.items[row_1];
    const r2 = src_snap.constraints.items[row_2];
    const raw_b1 = if (sign_1 == .upper) r1.upper else r1.lower;
    const raw_b2 = if (sign_2 == .upper) r2.upper else r2.lower;
    if (!std.math.isFinite(raw_b1) or !std.math.isFinite(raw_b2)) return error.InfiniteRowBound;

    var b1 = try R.fromF64(raw_b1);
    if (sign_1 == .lower) b1 = try b1.neg();
    var b2 = try R.fromF64(raw_b2);
    if (sign_2 == .lower) b2 = try b2.neg();

    const w1 = try R.init(mult_1, 1);
    const w2 = try R.init(mult_2, 1);
    const agg_b = try (try w1.mul(b1)).add(try w2.mul(b2));
    noteRational(stats, agg_b);

    const a1 = try g.alloc(R, n);
    defer g.free(a1);
    @memset(a1, R.zero);
    const a2 = try g.alloc(R, n);
    defer g.free(a2);
    @memset(a2, R.zero);
    const agg_a = try g.alloc(R, n);
    defer g.free(agg_a);

    for (r1.terms) |t| {
        var coeff = try R.fromF64(t.coefficient);
        if (sign_1 == .lower) coeff = try coeff.neg();
        a1[t.variable] = try a1[t.variable].add(coeff);
    }
    for (r2.terms) |t| {
        var coeff = try R.fromF64(t.coefficient);
        if (sign_2 == .lower) coeff = try coeff.neg();
        a2[t.variable] = try a2[t.variable].add(coeff);
    }

    for (0..n) |j| {
        agg_a[j] = try (try w1.mul(a1[j])).add(try w2.mul(a2[j]));
        noteRational(stats, agg_a[j]);
    }

    if (canceled_var) |cv| {
        if (cv >= n or a1[cv].isZero() or a2[cv].isZero() or !agg_a[cv].isZero()) return error.InvalidCanceledVar;
    }

    const eff = try g.alloc(EffectiveVarBounds, n);
    defer g.free(eff);
    var has_active_int = false;
    for (0..n) |j| {
        if (agg_a[j].isZero()) {
            eff[j] = .{ .has_lo = false, .lo = R.zero, .lo_f64 = -model.inf, .has_hi = false, .hi = R.zero, .hi_f64 = model.inf };
            continue;
        }
        const eb = effectiveVarBounds(src_snap.variables.items[j]) catch |err| {
            if (stats) |s| s.skipped_domain += 1;
            return err;
        };
        if (!eb.has_lo and !eb.has_hi) {
            if (stats) |s| s.skipped_unbounded += 1;
            return error.UnboundedVariable;
        }
        eff[j] = eb;
        if (src_snap.variables.items[j].kind != .continuous) has_active_int = true;
    }
    if (!has_active_int) return error.NoIntegerVariables;

    const shifts = try g.alloc(BoundShift, n);
    defer g.free(shifts);
    const shift_bnd = try g.alloc(R, n);
    defer g.free(shift_bnd);

    var divisors: std.ArrayList(R) = .empty;
    defer divisors.deinit(g);

    var best_cand: ?CandidateResult = null;
    defer if (best_cand) |*bc| bc.proof.deinit();

    var saw_int_rhs = false;
    var saw_domain_skip = false;
    var saw_float_skip = false;

    // Two shift policies: 0 = LP-closest bound (Marchand-Wolsey standard), 1 = lower-preferred.
    for (0..2) |policy| {
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        var b_tilde = agg_b;
        var shift_ok = true;
        for (0..n) |j| {
            const aj = agg_a[j];
            if (aj.isZero()) {
                shifts[j] = .none;
                shift_bnd[j] = R.zero;
                continue;
            }
            const eb = eff[j];
            const pick_upper: bool = if (policy == 0) blk: {
                if (eb.has_lo and eb.has_hi) {
                    const dist_lo = @abs(x_snap[j] - eb.lo_f64);
                    const dist_hi = @abs(eb.hi_f64 - x_snap[j]);
                    break :blk dist_hi < dist_lo;
                }
                break :blk !eb.has_lo;
            } else !eb.has_lo;

            if (pick_upper) {
                shifts[j] = .upper;
                shift_bnd[j] = eb.hi;
                b_tilde = b_tilde.sub(aj.mul(eb.hi) catch {
                    shift_ok = false;
                    break;
                }) catch {
                    shift_ok = false;
                    break;
                };
            } else {
                shifts[j] = .lower;
                shift_bnd[j] = eb.lo;
                b_tilde = b_tilde.sub(aj.mul(eb.lo) catch {
                    shift_ok = false;
                    break;
                }) catch {
                    shift_ok = false;
                    break;
                };
            }
        }
        if (!shift_ok) {
            saw_domain_skip = true;
            if (stats) |s| s.skipped_domain += 1;
            continue;
        }

        divisors.clearRetainingCapacity();
        try divisors.append(g, R.one);

        if (g_opts.cmir and g_opts.max_divisors > 0) {
            for (0..n) |j| {
                if (divisors.items.len >= 1 + g_opts.max_divisors) break;
                const aj = agg_a[j];
                if (aj.isZero() or src_snap.variables.items[j].kind == .continuous) continue;
                const abs_d = if (aj.num < 0) (aj.neg() catch continue) else aj;
                if (abs_d.num <= 0) continue;
                var dup = false;
                for (divisors.items) |prev| {
                    if (prev.eql(abs_d) catch false) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try divisors.append(g, abs_d);
            }
        }

        for (divisors.items) |div_q| {
            if (stats) |s| s.divisors_tried += 1;
            const cand = buildCandidate(
                g,
                &src_snap,
                row_1,
                sign_1,
                mult_1,
                row_2,
                sign_2,
                mult_2,
                canceled_var,
                agg_a,
                shifts,
                shift_bnd,
                b_tilde,
                div_q,
                x_snap,
                g_opts,
                stats,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.IntegerRhs => {
                    saw_int_rhs = true;
                    continue;
                },
                error.NoViolation, error.ZeroCut => continue,
                error.InexactConversion => {
                    saw_float_skip = true;
                    if (stats) |s| s.skipped_float += 1;
                    continue;
                },
                error.Overflow, error.UnrepresentableFloat, error.InvalidRational, error.DivisionByZero => {
                    saw_domain_skip = true;
                    if (stats) |s| s.skipped_domain += 1;
                    continue;
                },
                else => return err,
            };

            if (best_cand == null or cand.efficacy > best_cand.?.efficacy) {
                if (best_cand) |*old| old.proof.deinit();
                best_cand = cand;
            } else {
                var drop = cand;
                drop.proof.deinit();
            }
        }
    }

    if (stats) |s| s.derive_ns +|= elapsed(g_opts, derive_start);

    var winner = best_cand orelse {
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return if (saw_float_skip)
            error.InexactConversion
        else if (saw_domain_skip)
            error.Overflow
        else if (saw_int_rhs)
            error.IntegerRhs
        else
            error.NoViolation;
    };
    best_cand = null;
    var winner_owned = true;
    defer if (winner_owned) winner.proof.deinit();

    const verify_start = stamp(g_opts);
    const ok = winner.proof.verify(&winner.proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(g_opts, verify_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(g_opts, verify_start);
    if (!ok) {
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.InvalidAggrMirProof;
    }

    if (!guard.check() or !winner.proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    if (stats) |s| s.compiled += 1;
    winner_owned = false;
    return winner.proof;
}

fn isIgnorableSkip(err: anyerror) bool {
    return switch (err) {
        error.InfiniteRowBound,
        error.UnboundedVariable,
        error.NoIntegerVariables,
        error.InfeasibleBounds,
        error.IntegerRhs,
        error.TimeLimit,
        error.NoViolation,
        error.ZeroCut,
        error.Overflow,
        error.UnrepresentableDyadic,
        error.UnrepresentableFloat,
        error.InexactConversion,
        error.InvalidRational,
        error.DivisionByZero,
        => true,
        else => false,
    };
}

const OrientedRef = struct {
    row: usize,
    sign: RowSign,
    coeff: R,
};

const StagedCut = struct {
    terms: []model.Term,
    rhs: f64,
    efficacy: f64,
    row_1: usize,
    row_2: usize,
    mult_1: i128,
    mult_2: i128,
};

fn stagedCutBetter(_: void, a: StagedCut, b: StagedCut) bool {
    if (a.efficacy != b.efficacy) return a.efficacy > b.efficacy;
    if (a.row_1 != b.row_1) return a.row_1 < b.row_1;
    if (a.row_2 != b.row_2) return a.row_2 < b.row_2;
    if (a.mult_1 != b.mult_1) return a.mult_1 < b.mult_1;
    if (a.mult_2 != b.mult_2) return a.mult_2 < b.mult_2;
    return a.rhs < b.rhs;
}

fn sameCutRow(a_terms: []const model.Term, a_rhs: f64, b_terms: []const model.Term, b_rhs: f64) bool {
    if (!bitsEq(a_rhs, b_rhs) or a_terms.len != b_terms.len) return false;
    for (a_terms, b_terms) |u, v| {
        if (u.variable != v.variable or !bitsEq(u.coefficient, v.coefficient)) return false;
    }
    return true;
}

fn existsInModel(m: *const model.Model, terms: []const model.Term, rhs: f64) bool {
    for (m.constraints.items) |r| {
        if (!std.math.isFinite(r.lower) and sameCutRow(r.terms, r.upper, terms, rhs)) return true;
    }
    return false;
}

/// Atomic batch separator deriving exact-rational 2-row aggregated MIR/c-MIR cuts from `m`
/// at `lp.x`, independently verifying every proof against `m`, and committing up to `limit`
/// highest-efficacy cuts atomically (0 cuts on OOM or source drift).
pub fn separate(
    m: *model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: *Stats,
) !usize {
    return separateVerifiedOnOriginal(m, m, lp, limit, options, stats);
}

/// Atomic batch separator deriving exact-rational 2-row aggregated MIR/c-MIR cuts purely from
/// the ORIGINAL unrelaxed MILP `original_m`, verifying every proof via `AggrMirProof.verify(original_m)`,
/// evaluating strict LP violation at `lp.x` (from `target_m`), and committing up to `limit`
/// deduplicated highest-efficacy cuts to `target_m` atomically.
pub fn separateVerifiedOnOriginal(
    target_m: *model.Model,
    original_m: *const model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: *Stats,
) !usize {
    if (limit == 0) return 0;
    if (GuardedClock.upstreamMutated(options.clock)) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    const g = target_m.allocator;
    const n = original_m.variables.items.len;
    if (lp.status != .optimal or n == 0 or target_m.variables.items.len != n or lp.x.len != n) {
        stats.rejected_source += 1;
        return 0;
    }
    if (original_m.constraints.items.len < 2) return 0;

    var orig_snap = original_m.clone(g) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer orig_snap.deinit();

    var target_snap = target_m.clone(g) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer target_snap.deinit();

    const x_snap = g.dupe(f64, lp.x) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer g.free(x_snap);

    validateLinearModel(&orig_snap) catch {
        stats.rejected_source += 1;
        return 0;
    };
    validateLinearModel(&target_snap) catch {
        stats.rejected_source += 1;
        return 0;
    };
    for (orig_snap.variables.items, target_snap.variables.items) |ov, tv| {
        if (ov.kind != tv.kind) {
            stats.rejected_source += 1;
            return 0;
        }
    }
    if (!sameModelExact(&target_snap, &lp.source)) {
        stats.rejected_source += 1;
        return 0;
    }
    for (x_snap) |xv| {
        if (!std.math.isFinite(xv)) {
            stats.rejected_source += 1;
            return 0;
        }
    }

    const upstream_parent = if (options.clock) |c| GuardedClock.upstream(c) else null;
    var guard = ClockGuard{
        .orig_snap = &orig_snap,
        .orig_live = original_m,
        .target_snap = &target_snap,
        .target_live = target_m,
        .lp_source = &lp.source,
        .x_snap = x_snap,
        .x_live = lp.x,
        .inner = options.clock,
        .observer = ObserverLatch.linkShared(upstream_parent, options.max_time_ns),
    };
    errdefer guard.observer.stop();
    var wrapped = GuardedClock{
        .inner = if (options.clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &guard.observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    var g_opts = options;
    if (options.clock != null) {
        g_opts.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    }
    const batch_start = stamp(g_opts);
    if (!guard.check()) {
        stats.rejected_source += 1;
        return 0;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        stats.stopped_budget += 1;
        return 0;
    }

    // 1. Identify fractional integer/binary variables at x_lp.
    const is_frac = try g.alloc(bool, n);
    defer g.free(is_frac);
    @memset(is_frac, false);
    var any_frac = false;
    for (orig_snap.variables.items, 0..) |v, j| {
        if (v.kind == .continuous) continue;
        const xv = x_snap[j];
        const dist = @min(xv - @floor(xv), @ceil(xv) - xv);
        if (dist > 1e-6) {
            is_frac[j] = true;
            any_frac = true;
        }
    }
    if (!any_frac) return 0;

    const nrows = orig_snap.constraints.items.len;
    const touches_frac = try g.alloc(bool, nrows);
    defer g.free(touches_frac);
    @memset(touches_frac, false);

    // Build per-variable oriented-row incidence lists for exact opposite-sign cancellation.
    const pos_rows = try g.alloc(std.ArrayList(OrientedRef), n);
    @memset(pos_rows, .empty);
    defer {
        for (pos_rows) |*l| l.deinit(g);
        g.free(pos_rows);
    }
    const neg_rows = try g.alloc(std.ArrayList(OrientedRef), n);
    @memset(neg_rows, .empty);
    defer {
        for (neg_rows) |*l| l.deinit(g);
        g.free(neg_rows);
    }

    const TightOriented = struct { row: usize, sign: RowSign };
    const frac_tight = try g.alloc(std.ArrayList(TightOriented), n);
    @memset(frac_tight, .empty);
    defer {
        for (frac_tight) |*l| l.deinit(g);
        g.free(frac_tight);
    }

    // Scratch to aggregate duplicate variable terms within a single source row.
    const row_acc = try g.alloc(R, n);
    defer g.free(row_acc);
    @memset(row_acc, R.zero);
    const row_mark = try g.alloc(usize, n);
    defer g.free(row_mark);
    @memset(row_mark, 0);
    var row_nz: std.ArrayList(usize) = .empty;
    defer row_nz.deinit(g);

    var rstamp: usize = 0;
    const signs = [_]RowSign{ .upper, .lower };

    for (orig_snap.constraints.items, 0..) |r, r_idx| {
        rstamp += 1;
        row_nz.clearRetainingCapacity();
        var parse_ok = true;
        var act: f64 = 0.0;
        for (r.terms) |t| {
            const q = R.fromF64(t.coefficient) catch {
                parse_ok = false;
                break;
            };
            act += t.coefficient * x_snap[t.variable];
            if (row_mark[t.variable] != rstamp) {
                row_mark[t.variable] = rstamp;
                row_acc[t.variable] = q;
                try row_nz.append(g, t.variable);
            } else {
                row_acc[t.variable] = row_acc[t.variable].add(q) catch {
                    parse_ok = false;
                    break;
                };
            }
        }
        if (!parse_ok or !std.math.isFinite(act)) continue;

        for (row_nz.items) |j| {
            if (!row_acc[j].isZero() and is_frac[j]) {
                touches_frac[r_idx] = true;
                break;
            }
        }

        for (signs) |sgn| {
            const bnd = if (sgn == .upper) r.upper else r.lower;
            if (!std.math.isFinite(bnd)) continue;
            const slack = if (sgn == .upper) bnd - act else act - bnd;
            const is_tight = std.math.isFinite(slack) and slack <= 1.0 + 1e-6;

            for (row_nz.items) |j| {
                var c_j = row_acc[j];
                if (c_j.isZero()) continue;
                if (sgn == .lower) c_j = c_j.neg() catch continue;
                if (c_j.num > 0) {
                    if (pos_rows[j].items.len <= g_opts.max_col_degree) {
                        try pos_rows[j].append(g, .{ .row = r_idx, .sign = sgn, .coeff = c_j });
                    }
                } else {
                    if (neg_rows[j].items.len <= g_opts.max_col_degree) {
                        try neg_rows[j].append(g, .{ .row = r_idx, .sign = sgn, .coeff = c_j });
                    }
                }
                if (is_tight and frac_tight[j].items.len < g_opts.max_col_degree) {
                    try frac_tight[j].append(g, .{ .row = r_idx, .sign = sgn });
                }
            }
        }
    }

    var staged: std.ArrayList(StagedCut) = .empty;
    defer {
        for (staged.items) |sc| g.free(sc.terms);
        staged.deinit(g);
    }

    const PairKey = struct {
        r1: usize,
        s1: RowSign,
        r2: usize,
        s2: RowSign,
        m1: i128,
        m2: i128,
    };
    var tried_keys: std.ArrayList(PairKey) = .empty;
    defer tried_keys.deinit(g);

    var pair_opts = g_opts;
    if (pair_opts.max_coeff_mag == null) pair_opts.max_coeff_mag = g_opts.max_separate_coeff;

    const TryHelper = struct {
        fn tryOne(
            alloc: Allocator,
            orig_s: *const model.Model,
            target_s: *const model.Model,
            x_s: []const f64,
            r1_in: usize,
            s1_in: RowSign,
            r2_in: usize,
            s2_in: RowSign,
            m1_in: i128,
            m2_in: i128,
            cvar: ?usize,
            p_opts: Options,
            st: *Stats,
            keys: *std.ArrayList(PairKey),
            staged_list: *std.ArrayList(StagedCut),
        ) !bool {
            // Canonicalize pair ordering (r1 < r2) to avoid duplicate evaluations.
            var r1 = r1_in;
            var s1 = s1_in;
            var m1 = m1_in;
            var r2 = r2_in;
            var s2 = s2_in;
            var m2 = m2_in;
            if (r1 > r2) {
                std.mem.swap(usize, &r1, &r2);
                std.mem.swap(RowSign, &s1, &s2);
                std.mem.swap(i128, &m1, &m2);
            }
            if (r1 == r2) return false;
            const key = PairKey{ .r1 = r1, .s1 = s1, .r2 = r2, .s2 = s2, .m1 = m1, .m2 = m2 };
            for (keys.items) |prev| {
                if (prev.r1 == key.r1 and prev.s1 == key.s1 and prev.r2 == key.r2 and
                    prev.s2 == key.s2 and prev.m1 == key.m1 and prev.m2 == key.m2)
                {
                    return false;
                }
            }
            try keys.append(alloc, key);

            var proof = derivePair(alloc, orig_s, r1, s1, r2, s2, m1, m2, cvar, x_s, p_opts, st) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (isIgnorableSkip(err)) return true;
                return err;
            };
            defer proof.deinit();

            // Recompute exact efficacy for ranking.
            var viol_sum = cert.Sum{};
            viol_sum.add(-proof.rhs, 1.0);
            var norm_sq: f64 = 0.0;
            for (proof.terms) |t| {
                viol_sum.add(t.coefficient, x_s[t.variable]);
                norm_sq += t.coefficient * t.coefficient;
            }
            const viol = viol_sum.value() orelse return true;
            const norm = @sqrt(norm_sq);
            if (!std.math.isFinite(viol) or !std.math.isFinite(norm) or !(norm > 0.0)) return true;
            const eff_score = viol / norm;
            if (!std.math.isFinite(eff_score) or !(eff_score > 0.0)) return true;

            if (existsInModel(target_s, proof.terms, proof.rhs)) return true;
            for (staged_list.items) |prev| {
                if (sameCutRow(prev.terms, prev.rhs, proof.terms, proof.rhs)) return true;
            }

            // Atomic ownership transfer of `proof.terms` into `staged_list`.
            try staged_list.ensureUnusedCapacity(alloc, 1);
            staged_list.appendAssumeCapacity(.{
                .terms = proof.terms,
                .rhs = proof.rhs,
                .efficacy = eff_score,
                .row_1 = r1,
                .row_2 = r2,
                .mult_1 = m1,
                .mult_2 = m2,
            });
            proof.terms = &.{};
            return true;
        }
    };

    var pairs_tried: usize = 0;
    var budget_hit = false;

    // Tier 1 & Tier 2: Opposite-sign variable cancellation (pass 0 = continuous, pass 1 = integer/binary).
    cancel_pass: for (0..2) |pass| {
        for (0..n) |t| {
            const is_cont = orig_snap.variables.items[t].kind == .continuous;
            if ((pass == 0) != is_cont) continue;
            const plist = pos_rows[t].items;
            const nlist = neg_rows[t].items;
            if (plist.len == 0 or nlist.len == 0) continue;
            if (plist.len > g_opts.max_col_degree or nlist.len > g_opts.max_col_degree) continue;

            for (plist) |o1| {
                for (nlist) |o2| {
                    if (pairs_tried >= g_opts.max_pairs) break :cancel_pass;
                    if (guard.observer.expired or guard.observer.stopped or GuardedClock.budgetExceeded(g_opts.clock, g_opts.max_time_ns, batch_start)) {
                        budget_hit = true;
                        break :cancel_pass;
                    }
                    if (!guard.check()) {
                        stats.rejected_source += 1;
                        return 0;
                    }
                    if (o1.row == o2.row) continue;
                    if (!touches_frac[o1.row] and !touches_frac[o2.row]) continue;

                    // Exact canceling multipliers: w1 * o1.coeff + w2 * o2.coeff == 0
                    // => w1 / w2 == (-o2.coeff) / o1.coeff (reduced to lowest positive integers).
                    const neg_c2 = o2.coeff.neg() catch continue;
                    const ratio = neg_c2.div(o1.coeff) catch continue;
                    if (ratio.num <= 0 or ratio.den <= 0) continue;
                    const w1_u = magnitude(ratio.num) catch continue;
                    const w2_u: u128 = @intCast(ratio.den);
                    if (w1_u == 0 or w2_u == 0 or w1_u > g_opts.max_multiplier or w2_u > g_opts.max_multiplier) continue;

                    const ran = TryHelper.tryOne(
                        g,
                        &orig_snap,
                        &target_snap,
                        x_snap,
                        o1.row,
                        o1.sign,
                        o2.row,
                        o2.sign,
                        ratio.num,
                        ratio.den,
                        t,
                        pair_opts,
                        stats,
                        &tried_keys,
                        &staged,
                    ) catch |err| switch (err) {
                        error.SourceMutated => return 0,
                        else => return err,
                    };
                    if (ran) {
                        pairs_tried += 1;
                        stats.cancel_pairs_tried += 1;
                    }
                }
            }
        }
    }

    // Tier 3: Unit (1, 1) aggregation of tight/nearly-tight oriented rows sharing a variable
    // where at least one row touches a fractional integer variable (fractional-shared first).
    if (!budget_hit and pairs_tried < g_opts.max_pairs) {
        unit_pass: for (0..2) |phase| {
            for (0..n) |j| {
                if ((phase == 0) != is_frac[j]) continue;
                const tlist = frac_tight[j].items;
                if (tlist.len < 2) continue;
                for (0..tlist.len) |a_idx| {
                    for (a_idx + 1..tlist.len) |b_idx| {
                        if (pairs_tried >= g_opts.max_pairs) break :unit_pass;
                        if (guard.observer.expired or guard.observer.stopped or GuardedClock.budgetExceeded(g_opts.clock, g_opts.max_time_ns, batch_start)) {
                            budget_hit = true;
                            break :unit_pass;
                        }
                        if (!guard.check()) {
                            stats.rejected_source += 1;
                            return 0;
                        }
                        const o1 = tlist[a_idx];
                        const o2 = tlist[b_idx];
                        if (o1.row == o2.row) continue;
                        if (!touches_frac[o1.row] and !touches_frac[o2.row]) continue;

                        const ran = TryHelper.tryOne(
                            g,
                            &orig_snap,
                            &target_snap,
                            x_snap,
                            o1.row,
                            o1.sign,
                            o2.row,
                            o2.sign,
                            1,
                            1,
                            null,
                            pair_opts,
                            stats,
                            &tried_keys,
                            &staged,
                        ) catch |err| switch (err) {
                            error.SourceMutated => return 0,
                            else => return err,
                        };
                        if (ran) {
                            pairs_tried += 1;
                            stats.unit_pairs_tried += 1;
                        }
                    }
                }
            }
        }
    }

    if (budget_hit) stats.stopped_budget += 1;

    if (staged.items.len > 1) {
        std.mem.sort(StagedCut, staged.items, {}, stagedCutBetter);
    }
    const take = @min(limit, staged.items.len);

    // Reserve capacity BEFORE the final `Clock.now` + source-match check so committing cannot fail or invoke callbacks.
    try target_m.constraints.ensureUnusedCapacity(g, take);
    _ = stamp(g_opts);
    if (!guard.check()) {
        stats.rejected_source += 1;
        return 0;
    }

    if (guard.observer.expired or guard.observer.stopped) {
        if (!budget_hit) stats.stopped_budget += 1;
        return 0;
    }

    for (0..take) |idx| {
        const sc = &staged.items[idx];
        target_m.constraints.appendAssumeCapacity(.{
            .terms = sc.terms,
            .lower = -model.inf,
            .upper = sc.rhs,
        });
        // Single-defer ownership: clear transferred slice so `staged`'s defer frees only unselected tail.
        sc.terms = &.{};
    }
    stats.admitted += take;
    return take;
}
