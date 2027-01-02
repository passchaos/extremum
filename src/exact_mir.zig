//! Checked exact-rational 1-row Mixed-Integer Rounding (MIR / c-MIR) cut
//! separation and independent proof verification (`extremum.exact_mir`).
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Converts any finite-bounded source row `sum a_j x_j <= U` (`.upper`) or
//!   `-sum a_j x_j <= -L` (`.lower`) to non-negative shifted variables
//!   `y_j = x_j - l_j >= 0` (`.lower` shift) or `y_j = u_j - x_j >= 0` (`.upper`
//!   complementation shift) using exact finite domain bounds (inward integer
//!   `ceil`/`floor` for integer/binary variables, exact dyadic bounds for
//!   continuous variables), failing closed on free `(-inf, +inf)` nonzero terms
//!   or `i128` overflow.
//! - Scales by a strictly positive rational divisor `delta > 0` (testing `delta = 1`
//!   and distinct positive integer/binary coefficients `|d_k|` for c-MIR):
//!     `sum_{j in I} alpha_j y_j + sum_{j in C} alpha_j y_j <= beta`
//!   (`alpha_j = d_j / delta`, `beta = b_tilde / delta`, `f_0 = beta - floor(beta)`
//!   with `0 < f_0 < 1`).
//! - Applies the exact Nemhauser–Wolsey / Marchand–Wolsey MIR inequality:
//!   - Integer/binary `j in I` (`a_fl = floor(alpha_j)`, `f_j = alpha_j - a_fl`):
//!       `mir_coeff[j] = a_fl + max(0, (f_j - f_0) / (1 - f_0))`
//!   - Continuous `j in C`:
//!       `mir_coeff[j] = 0` if `alpha_j >= 0` (valid relaxation since `y_j >= 0`),
//!       `mir_coeff[j] = alpha_j / (1 - f_0)` if `alpha_j < 0`
//!   - Right-hand side: `mir_rhs = floor(beta)`.
//! - Un-shifts back to original `x` coordinates, clears denominators via checked
//!   `lcm`/`gcd` to a primitive integer inequality `sum int_coeffs[j] x_j <= int_rhs`,
//!   verifies lossless binary64 storage + canonical shift representability (never
//!   dropping tiny coefficients!), verifies strict LP violation at `x_lp`, and
//!   re-verifies the entire derivation algebraically inside `MirProof.verify`.
const std = @import("std");
const model = @import("model.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const rp = @import("rational_presolve.zig");
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source changes during callbacks fail closed (`error.SourceMutated`
/// in `deriveWithDivisor`/`deriveRow`, or zero-cut atomic rejection in `separate`).
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const RowSign = enum {
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const BoundShift = enum {
    /// Variable has zero coefficient in the source row.
    none,
    /// Shifted to finite lower bound: `y_j = x_j - eff_lo_j >= 0`.
    lower,
    /// Complemented at finite upper bound: `y_j = eff_hi_j - x_j >= 0`.
    upper,
};

pub const Options = struct {
    /// Enable c-MIR divisor scaling over distinct positive `|d_k|` of integer/binary variables.
    cmir: bool = true,
    /// Maximum number of distinct non-unit c-MIR divisors tested per shift policy.
    max_divisors: usize = 8,
    max_cuts_per_round: usize = 8,
    max_total_cuts: usize = 64,
    /// Optional cap on primitive integer `|int_coeffs[j]|` and `|int_rhs|` (`null` = any exact binary64 integer).
    max_coeff_mag: ?u128 = null,
    /// Default primitive integer magnitude cap applied by `separate` when `max_coeff_mag == null`
    /// to preserve floating-point LP conditioning (skips whole candidate cut, never drops terms).
    max_separate_coeff: u128 = 1 << 16,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    rounds: usize = 0,
    node_rounds: usize = 0,
    node_admitted: usize = 0,
    stopped_budget: usize = 0,
    rows_scanned: usize = 0,
    divisors_tried: usize = 0,
    compiled: usize = 0,
    admitted: usize = 0,
    no_violation: usize = 0,
    integer_rhs: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    rejected_source: usize = 0,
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

/// Self-contained certificate of an exact-rational 1-row MIR / c-MIR cut
/// `sum_{t in terms} t.coefficient * x_{t.variable} <= rhs`.
pub const MirProof = struct {
    allocator: Allocator,
    source: model.Model,
    source_row: usize,
    sign: RowSign,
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

    pub fn deinit(p: *MirProof) void {
        p.source.deinit();
        p.allocator.free(p.shifts);
        p.allocator.free(p.mir_coeffs);
        p.allocator.free(p.source_coeffs);
        p.allocator.free(p.int_coeffs);
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const MirProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently re-verifies in checked exact arithmetic (`Rational` / `i128` / `i256`):
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. `(source_row, sign)` extracts exact coefficients `a[j]` and finite RHS `b`,
    ///    and `shifts` validly maps every nonzero variable (`a[j] != 0`) to a finite
    ///    bound (`y_j = x_j - eff_lo_j >= 0` or `eff_hi_j - x_j >= 0`) with at least
    ///    one active integer/binary variable;
    /// 3. `divisor > 0` yields `beta = b_tilde / divisor` with fractional part
    ///    `0 < f_0 = beta - floor(beta) < 1` and `mir_rhs == floor(beta)`;
    /// 4. Every `mir_coeffs[j]` matches the exact MIR formula on integer/binary vs
    ///    continuous variables;
    /// 5. Un-shifting produces `source_coeffs` and `source_rhs`, `scale > 0` maps them
    ///    to primitive (`gcd == 1`) exact integers `(int_coeffs, int_rhs)`, and `terms`/`rhs`
    ///    store every nonzero coefficient losslessly in binary64 (plus exact canonical
    ///    shift representability when all model lower bounds are finite).
    pub fn verify(p: *const MirProof, m: *const model.Model) !bool {
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        if (n == 0 or p.source_row >= m.constraints.items.len) return false;
        if (p.shifts.len != n or p.mir_coeffs.len != n or p.source_coeffs.len != n or p.int_coeffs.len != n) return false;
        if (!p.divisor.valid() or p.divisor.num <= 0) return false;
        if (!p.scale.valid() or p.scale.num <= 0) return false;
        if (!p.mir_rhs.valid() or p.mir_rhs.den != 1 or !p.source_rhs.valid()) return false;

        const row = m.constraints.items[p.source_row];
        const raw_bound = if (p.sign == .upper) row.upper else row.lower;
        if (!std.math.isFinite(raw_bound)) return false;
        var b = R.fromF64(raw_bound) catch return false;
        if (p.sign == .lower) b = try b.neg();

        var a_stack: [64]R = undefined;
        var a_heap: ?[]R = null;
        defer if (a_heap) |ah| p.allocator.free(ah);
        const a: []R = if (n <= a_stack.len) a_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            a_heap = s;
            break :blk s;
        };
        @memset(a, R.zero);

        var bnd_stack: [64]R = undefined;
        var bnd_heap: ?[]R = null;
        defer if (bnd_heap) |bh| p.allocator.free(bh);
        const shift_bnd: []R = if (n <= bnd_stack.len) bnd_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            bnd_heap = s;
            break :blk s;
        };
        @memset(shift_bnd, R.zero);

        for (row.terms) |t| {
            if (t.variable >= n) return false;
            var coeff = R.fromF64(t.coefficient) catch return false;
            if (p.sign == .lower) coeff = try coeff.neg();
            a[t.variable] = try a[t.variable].add(coeff);
        }

        var b_tilde = b;
        var has_active_int = false;
        for (0..n) |j| {
            const aj = a[j];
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
                    b_tilde = try b_tilde.sub(try aj.mul(eb.lo));
                },
                .upper => {
                    if (!eb.has_hi) return false;
                    shift_bnd[j] = eb.hi;
                    b_tilde = try b_tilde.sub(try aj.mul(eb.hi));
                },
            }
            if (mv.kind != .continuous) has_active_int = true;
        }
        if (!has_active_int) return false;

        const beta = try b_tilde.div(p.divisor);
        const b_floor = try rp.floorInt(beta);
        const f_0 = try beta.sub(b_floor);
        if (f_0.num <= 0 or !rationalLess(f_0, R.one)) return false;
        if (!try p.mir_rhs.eql(b_floor)) return false;
        const one_minus_f0 = try R.one.sub(f_0);

        var exp_src_rhs = b_floor;
        for (0..n) |j| {
            const aj = a[j];
            const sh = p.shifts[j];
            const mv = m.variables.items[j];
            var exp_mir = R.zero;
            if (!aj.isZero()) {
                const dj = if (sh == .lower) aj else try aj.neg();
                const alpha_j = try dj.div(p.divisor);
                if (mv.kind != .continuous) {
                    const a_fl = try rp.floorInt(alpha_j);
                    const f_j = try alpha_j.sub(a_fl);
                    if (rationalLessEq(f_j, f_0)) {
                        exp_mir = a_fl;
                    } else {
                        const num_diff = try f_j.sub(f_0);
                        exp_mir = try a_fl.add(try num_diff.div(one_minus_f0));
                    }
                } else {
                    exp_mir = if (alpha_j.num >= 0) R.zero else try alpha_j.div(one_minus_f0);
                }
            }
            if (!p.mir_coeffs[j].valid() or !try p.mir_coeffs[j].eql(exp_mir)) return false;

            var exp_src = R.zero;
            switch (sh) {
                .none => {},
                .lower => {
                    exp_src = exp_mir;
                    if (!exp_mir.isZero() and !shift_bnd[j].isZero()) {
                        exp_src_rhs = try exp_src_rhs.add(try exp_mir.mul(shift_bnd[j]));
                    }
                },
                .upper => {
                    exp_src = try exp_mir.neg();
                    if (!exp_mir.isZero() and !shift_bnd[j].isZero()) {
                        exp_src_rhs = try exp_src_rhs.sub(try exp_mir.mul(shift_bnd[j]));
                    }
                },
            }
            if (!p.source_coeffs[j].valid() or !try p.source_coeffs[j].eql(exp_src)) return false;
        }
        if (!try p.source_rhs.eql(exp_src_rhs)) return false;

        // Verify positive rational `scale` maps `(source_coeffs, source_rhs)` to primitive `(int_coeffs, int_rhs)`.
        const int_rhs_q = R.init(p.int_rhs, 1) catch return false;
        if (!try (try p.source_rhs.mul(p.scale)).eql(int_rhs_q)) return false;

        var div_gcd: u128 = magnitude(p.int_rhs) catch return false;
        var any_nonzero = false;
        for (0..n) |j| {
            const int_j_q = R.init(p.int_coeffs[j], 1) catch return false;
            if (!try (try p.source_coeffs[j].mul(p.scale)).eql(int_j_q)) return false;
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
        if (!try rhs_rt.eql(int_rhs_q)) return false;

        var cursor: usize = 0;
        for (p.int_coeffs, 0..) |ic, j| if (ic != 0) {
            if (cursor >= p.terms.len or p.terms[cursor].variable != j) return false;
            const cf = p.terms[cursor].coefficient;
            if (!std.math.isFinite(cf)) return false;
            const cf_rt = R.fromF64(cf) catch return false;
            const ic_q = R.init(ic, 1) catch return false;
            if (!try cf_rt.eql(ic_q)) return false;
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
    proof: MirProof,
    efficacy: f64,
};

fn buildCandidate(
    g: Allocator,
    source_model: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    a: []const R,
    b: R,
    shifts_in: []const BoundShift,
    shift_bnd: []const R,
    divisor: R,
    x_lp: []const f64,
    max_coeff_mag: ?u128,
    stats: ?*Stats,
) !CandidateResult {
    @setFloatMode(.strict);
    if (!divisor.valid() or divisor.num <= 0) return error.InvalidDivisor;
    noteRational(stats, divisor);
    if (stats) |s| s.divisors_tried += 1;

    const n = source_model.variables.items.len;
    var b_tilde = b;
    var has_active_int = false;
    for (0..n) |j| {
        const aj = a[j];
        if (aj.isZero()) continue;
        b_tilde = try b_tilde.sub(try aj.mul(shift_bnd[j]));
        if (source_model.variables.items[j].kind != .continuous) has_active_int = true;
    }
    if (!has_active_int) return error.NoIntegerVariables;
    noteRational(stats, b_tilde);

    const beta = try b_tilde.div(divisor);
    noteRational(stats, beta);
    const b_floor = try rp.floorInt(beta);
    const f_0 = try beta.sub(b_floor);
    if (f_0.isZero()) return error.IntegerRhs;
    if (f_0.num < 0 or !rationalLess(f_0, R.one)) return error.InvalidRational;
    const one_minus_f0 = try R.one.sub(f_0);

    var slices_owned = true;
    const shifts = try g.dupe(BoundShift, shifts_in);
    errdefer if (slices_owned) g.free(shifts);

    const mir_coeffs = try g.alloc(R, n);
    errdefer if (slices_owned) g.free(mir_coeffs);

    const source_coeffs = try g.alloc(R, n);
    errdefer if (slices_owned) g.free(source_coeffs);

    var src_rhs = b_floor;
    for (0..n) |j| {
        const aj = a[j];
        const sh = shifts[j];
        const mv = source_model.variables.items[j];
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
                    mc = try a_fl.add(try (try f_j.sub(f_0)).div(one_minus_f0));
                }
            } else {
                mc = if (alpha_j.num >= 0) R.zero else try alpha_j.div(one_minus_f0);
            }
        }
        mir_coeffs[j] = mc;
        noteRational(stats, mc);

        switch (sh) {
            .none => source_coeffs[j] = R.zero,
            .lower => {
                source_coeffs[j] = mc;
                if (!mc.isZero() and !shift_bnd[j].isZero()) {
                    src_rhs = try src_rhs.add(try mc.mul(shift_bnd[j]));
                }
            },
            .upper => {
                source_coeffs[j] = try mc.neg();
                if (!mc.isZero() and !shift_bnd[j].isZero()) {
                    src_rhs = try src_rhs.sub(try mc.mul(shift_bnd[j]));
                }
            },
        }
        noteRational(stats, source_coeffs[j]);
    }
    noteRational(stats, src_rhs);

    // Clear denominators via LCM and reduce by GCD to primitive exact i128 integers.
    var multiple: i128 = src_rhs.den;
    for (source_coeffs) |sc| multiple = try lcmPos(multiple, sc.den);
    const lcm_bits = bitWidth(@intCast(multiple));
    if (stats) |s| s.max_scale_bits = @max(s.max_scale_bits, lcm_bits);

    const int_coeffs = try g.alloc(i128, n);
    errdefer if (slices_owned) g.free(int_coeffs);

    var int_rhs = try std.math.mul(i128, src_rhs.num, @divExact(multiple, src_rhs.den));
    var div_gcd: u128 = try magnitude(int_rhs);
    var any_nonzero = false;
    for (int_coeffs, source_coeffs) |*ic, sc| {
        const val = try std.math.mul(i128, sc.num, @divExact(multiple, sc.den));
        ic.* = val;
        const mag = try magnitude(val);
        if (mag != 0) {
            any_nonzero = true;
            div_gcd = if (div_gcd == 0) mag else std.math.gcd(div_gcd, mag);
        }
    }
    if (!any_nonzero) return error.ZeroCut;
    const common: i128 = std.math.cast(i128, div_gcd) orelse return error.Overflow;
    for (int_coeffs) |*ic| ic.* = @divExact(ic.*, common);
    int_rhs = @divExact(int_rhs, common);
    if (max_coeff_mag) |cap_mag| {
        if ((try magnitude(int_rhs)) > cap_mag) return error.InexactConversion;
        for (int_coeffs) |ic| if ((try magnitude(ic)) > cap_mag) return error.InexactConversion;
    }
    const scale = try R.init(multiple, common);
    noteRational(stats, scale);

    // Lossless binary64 conversion of every nonzero term and RHS.
    var term_list: std.ArrayList(model.Term) = .empty;
    defer term_list.deinit(g);
    var l1_norm: f64 = 0.0;
    for (int_coeffs, 0..) |ic, j| if (ic != 0) {
        const q_ic = try R.init(ic, 1);
        const f_val = try q_ic.toF64Exact();
        if (!try (try R.fromF64(f_val)).eql(q_ic)) return error.InexactConversion;
        try term_list.append(g, .{ .variable = j, .coefficient = f_val });
        l1_norm += @abs(f_val);
    };

    const rhs_q = try R.init(int_rhs, 1);
    const rhs_f64 = try rhs_q.toF64Exact();
    if (!try (try R.fromF64(rhs_f64)).eql(rhs_q)) return error.InexactConversion;

    var all_finite_lo = true;
    for (source_model.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
        all_finite_lo = false;
        break;
    };
    if (all_finite_lo) {
        var shifted = cert.Sum{};
        shifted.add(rhs_f64, 1);
        for (term_list.items) |t| shifted.add(-t.coefficient, source_model.variables.items[t.variable].lower);
        if (shifted.exactValue() == null) return error.InexactConversion;
    }

    // Strict exact violation check at `x_lp` (`sum g_j * x_lp[j] - rhs > 0`).
    var violation = cert.Sum{};
    for (term_list.items) |t| violation.add(t.coefficient, x_lp[t.variable]);
    violation.add(-rhs_f64, 1);
    if (!violation.valid or violation.negative or violation.zero()) return error.NoViolation;
    const viol_val = violation.value() orelse return error.NoViolation;
    if (viol_val <= 0 or l1_norm <= 0 or !std.math.isFinite(l1_norm)) return error.NoViolation;
    const efficacy = viol_val / l1_norm;

    const terms_owned = try term_list.toOwnedSlice(g);
    errdefer if (slices_owned) g.free(terms_owned);

    var src_clone = try source_model.clone(g);
    errdefer src_clone.deinit();

    const proof = MirProof{
        .allocator = g,
        .source = src_clone,
        .source_row = row_idx,
        .sign = sign,
        .shifts = shifts,
        .divisor = divisor,
        .mir_coeffs = mir_coeffs,
        .mir_rhs = b_floor,
        .source_coeffs = source_coeffs,
        .source_rhs = src_rhs,
        .scale = scale,
        .int_coeffs = int_coeffs,
        .int_rhs = int_rhs,
        .terms = terms_owned,
        .rhs = rhs_f64,
        .lcm_bits = lcm_bits,
    };
    slices_owned = false;
    return .{ .proof = proof, .efficacy = efficacy };
}

/// Derive and verify an exact `MirProof` for an explicit `(row_idx, sign, shifts, divisor)`
/// tuple at fractional LP point `x_lp`.
pub fn deriveWithDivisor(
    g: Allocator,
    m: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    shifts_in: []const BoundShift,
    divisor: R,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !MirProof {
    if (stats) |s| s.rows_scanned += 1;
    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer source.deinit();

    const x_snap = g.dupe(f64, x_lp) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(x_snap);

    const shifts_snap = g.dupe(BoundShift, shifts_in) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(shifts_snap);

    const start = stamp(options);

    validateLinearModel(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    const n = source.variables.items.len;
    if (n == 0 or row_idx >= source.constraints.items.len or x_snap.len != n or shifts_snap.len != n) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.DimensionMismatch;
    }
    for (x_snap) |xv| if (!std.math.isFinite(xv)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidPoint;
    };

    const row = source.constraints.items[row_idx];
    const raw_bound = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw_bound)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_unbounded += 1;
        }
        return error.InfiniteRowBound;
    }
    var b = R.fromF64(raw_bound) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };
    if (sign == .lower) b = b.neg() catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };

    const a = g.alloc(R, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(a);
    @memset(a, R.zero);

    for (row.terms) |t| {
        var c = R.fromF64(t.coefficient) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        if (sign == .lower) c = c.neg() catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        a[t.variable] = a[t.variable].add(c) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
    }

    const shift_bnd = g.alloc(R, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(shift_bnd);
    @memset(shift_bnd, R.zero);

    for (0..n) |j| {
        if (a[j].isZero()) {
            if (shifts_snap[j] != .none) {
                if (stats) |s| s.derive_ns +|= elapsed(options, start);
                return error.InvalidShift;
            }
            continue;
        }
        const eb = effectiveVarBounds(source.variables.items[j]) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        switch (shifts_snap[j]) {
            .none => {
                if (stats) |s| s.derive_ns +|= elapsed(options, start);
                return error.InvalidShift;
            },
            .lower => {
                if (!eb.has_lo) {
                    if (stats) |s| {
                        s.derive_ns +|= elapsed(options, start);
                        s.skipped_unbounded += 1;
                    }
                    return error.UnboundedVariable;
                }
                shift_bnd[j] = eb.lo;
            },
            .upper => {
                if (!eb.has_hi) {
                    if (stats) |s| {
                        s.derive_ns +|= elapsed(options, start);
                        s.skipped_unbounded += 1;
                    }
                    return error.UnboundedVariable;
                }
                shift_bnd[j] = eb.hi;
            },
        }
    }

    var cand = buildCandidate(g, &source, row_idx, sign, a, b, shifts_snap, shift_bnd, divisor, x_snap, options.max_coeff_mag, stats) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            switch (err) {
                error.IntegerRhs => s.integer_rhs += 1,
                error.NoViolation, error.ZeroCut => s.no_violation += 1,
                error.InexactConversion => s.skipped_float += 1,
                error.NoIntegerVariables => s.skipped_unbounded += 1,
                error.Overflow, error.UnrepresentableDyadic, error.InvalidRational, error.InvalidDivisor => s.skipped_domain += 1,
                else => {},
            }
        }
        return err;
    };
    errdefer cand.proof.deinit();

    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    const verify_start = stamp(options);
    const ok = cand.proof.verify(&cand.proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
    if (!ok) return error.InvalidMirProof;

    var same_x = x_snap.len == x_lp.len;
    if (same_x) {
        for (x_snap, x_lp) |u, v| {
            if (@as(u64, @bitCast(u)) != @as(u64, @bitCast(v))) {
                same_x = false;
                break;
            }
        }
    }
    if (!cand.proof.matches(m) or !same_x or !std.mem.eql(BoundShift, shifts_snap, shifts_in)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (stats) |s| s.compiled += 1;
    return cand.proof;
}

/// Separate and verify the strongest 1-row MIR / c-MIR `MirProof` from `(row_idx, sign)`
/// on `m` at fractional LP point `x_lp`.
/// Evaluates closest-bound complementation and lower-preferred shifting across `delta = 1`
/// and up to `options.max_divisors` distinct `|d_k|` of active integer/binary variables.
pub fn deriveRow(
    g: Allocator,
    m: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !MirProof {
    @setFloatMode(.strict);
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    if (stats) |s| s.rows_scanned += 1;

    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer source.deinit();

    const x_snap = g.dupe(f64, x_lp) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(x_snap);

    const start = stamp(options);

    validateLinearModel(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    const n = source.variables.items.len;
    if (n == 0 or row_idx >= source.constraints.items.len or x_snap.len != n) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.DimensionMismatch;
    }
    for (x_snap) |xv| if (!std.math.isFinite(xv)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidPoint;
    };

    const row = source.constraints.items[row_idx];
    const raw_bound = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw_bound)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_unbounded += 1;
        }
        return error.InfiniteRowBound;
    }

    var b = R.fromF64(raw_bound) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };
    if (sign == .lower) b = b.neg() catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };
    noteRational(stats, b);

    const a = g.alloc(R, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(a);
    @memset(a, R.zero);

    for (row.terms) |t| {
        var c = R.fromF64(t.coefficient) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        if (sign == .lower) c = c.neg() catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        a[t.variable] = a[t.variable].add(c) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        noteRational(stats, a[t.variable]);
    }

    const eb_all = g.alloc(EffectiveVarBounds, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(eb_all);

    var has_active_int = false;
    var has_two_sided = false;
    for (0..n) |j| {
        if (a[j].isZero()) {
            eb_all[j] = .{ .has_lo = false, .lo = R.zero, .lo_f64 = 0, .has_hi = false, .hi = R.zero, .hi_f64 = 0 };
            continue;
        }
        const eb = effectiveVarBounds(source.variables.items[j]) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        if (!eb.has_lo and !eb.has_hi) {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_unbounded += 1;
            }
            return error.UnboundedVariable;
        }
        if (eb.has_lo and eb.has_hi) has_two_sided = true;
        if (source.variables.items[j].kind != .continuous) has_active_int = true;
        eb_all[j] = eb;
    }
    if (!has_active_int) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_unbounded += 1;
        }
        return error.NoIntegerVariables;
    }

    const shifts_work = g.alloc(BoundShift, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(shifts_work);

    const bnd_work = g.alloc(R, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(bnd_work);

    const cand_indices = g.alloc(usize, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(cand_indices);

    var best_cand: ?CandidateResult = null;
    errdefer if (best_cand) |*bc| bc.proof.deinit();

    var saw_int_rhs = false;
    var saw_float_skip = false;
    var saw_domain_skip = false;

    const num_policies: usize = if (has_two_sided) 2 else 1;
    policy_loop: for (0..num_policies) |pol| {
        var differs_from_pol0 = false;
        for (0..n) |j| {
            if (a[j].isZero()) {
                shifts_work[j] = .none;
                bnd_work[j] = R.zero;
                continue;
            }
            const eb = eb_all[j];
            const use_lower: bool = if (!eb.has_hi)
                true
            else if (!eb.has_lo)
                false
            else if (pol == 0)
                // Policy 0 (Marchand-Wolsey closest-bound shift): minimizes shifted LP activity `y_j* >= 0`.
                (x_snap[j] - eb.lo_f64 <= eb.hi_f64 - x_snap[j])
            else
                // Policy 1: standard lower-bound shift whenever finite lower bound exists.
                true;

            const chosen_sh: BoundShift = if (use_lower) .lower else .upper;
            if (pol == 1 and chosen_sh != shifts_work[j]) differs_from_pol0 = true;
            shifts_work[j] = chosen_sh;
            bnd_work[j] = if (use_lower) eb.lo else eb.hi;
        }
        if (pol == 1 and !differs_from_pol0) continue;

        // Build deterministic list of positive rational divisors `delta`:
        // Always include `R.one`, plus up to `options.max_divisors` distinct `|a[j]|` on integer/binary `j`.
        var divisors: [25]R = undefined;
        var ndiv: usize = 0;
        divisors[ndiv] = R.one;
        ndiv += 1;

        if (options.cmir and options.max_divisors > 0) {
            const cap_div = @min(options.max_divisors, 24);
            var n_int_cands: usize = 0;
            for (0..n) |j| {
                if (!a[j].isZero() and source.variables.items[j].kind != .continuous) {
                    cand_indices[n_int_cands] = j;
                    n_int_cands += 1;
                }
            }
            // Prioritize fractional LP variables first, then descending `|a[j]|`, ties by lowest index `j`.
            const DivSortCtx = struct {
                x: []const f64,
                a_vec: []const R,
                fn less(ctx: @This(), lhs: usize, rhs: usize) bool {
                    const fl = ctx.x[lhs] != @round(ctx.x[lhs]);
                    const fr = ctx.x[rhs] != @round(ctx.x[rhs]);
                    if (fl != fr) return fl;
                    const al = R{ .num = if (ctx.a_vec[lhs].num < 0) -ctx.a_vec[lhs].num else ctx.a_vec[lhs].num, .den = ctx.a_vec[lhs].den };
                    const ar = R{ .num = if (ctx.a_vec[rhs].num < 0) -ctx.a_vec[rhs].num else ctx.a_vec[rhs].num, .den = ctx.a_vec[rhs].den };
                    if (rationalLess(ar, al)) return true;
                    if (rationalLess(al, ar)) return false;
                    return lhs < rhs;
                }
            };
            if (n_int_cands > 1) {
                // Guard `minInt(i128)` before sorting
                var safe_abs = true;
                for (cand_indices[0..n_int_cands]) |cj| if (a[cj].num == std.math.minInt(i128)) {
                    safe_abs = false;
                    break;
                };
                if (safe_abs) {
                    std.mem.sort(usize, cand_indices[0..n_int_cands], DivSortCtx{ .x = x_snap, .a_vec = a }, DivSortCtx.less);
                }
            }
            var added_cmir: usize = 0;
            for (cand_indices[0..n_int_cands]) |cj| {
                if (added_cmir >= cap_div) break;
                const abs_a = if (a[cj].num < 0) (a[cj].neg() catch continue) else a[cj];
                var seen = false;
                for (divisors[0..ndiv]) |prev_d| {
                    if (prev_d.eql(abs_a) catch true) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    divisors[ndiv] = abs_a;
                    ndiv += 1;
                    added_cmir += 1;
                }
            }
        }

        for (divisors[0..ndiv]) |div_q| {
            if (budgetExceeded(options, start)) {
                if (stats) |s| s.stopped_budget += 1;
                break :policy_loop;
            }
            const cand = buildCandidate(g, &source, row_idx, sign, a, b, shifts_work, bnd_work, div_q, x_snap, options.max_coeff_mag, stats) catch |err| {
                if (err == error.OutOfMemory) {
                    if (stats) |s| s.derive_ns +|= elapsed(options, start);
                    return err;
                }
                switch (err) {
                    error.IntegerRhs => saw_int_rhs = true,
                    error.InexactConversion => saw_float_skip = true,
                    error.Overflow, error.UnrepresentableDyadic, error.InvalidRational => saw_domain_skip = true,
                    else => {},
                }
                continue;
            };
            if (best_cand) |*prev| {
                if (cand.efficacy > prev.efficacy) {
                    prev.proof.deinit();
                    prev.* = cand;
                } else {
                    var discard = cand;
                    discard.proof.deinit();
                }
            } else {
                best_cand = cand;
            }
        }
    }

    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    var winner = best_cand orelse {
        if (stats) |s| {
            if (saw_float_skip) {
                s.skipped_float += 1;
            } else if (saw_domain_skip) {
                s.skipped_domain += 1;
            } else if (saw_int_rhs) {
                s.integer_rhs += 1;
            } else {
                s.no_violation += 1;
            }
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
    errdefer winner.proof.deinit();

    const verify_start = stamp(options);
    const ok = winner.proof.verify(&winner.proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
    if (!ok) return error.InvalidMirProof;

    var same_x = x_snap.len == x_lp.len;
    if (same_x) {
        for (x_snap, x_lp) |u, v| {
            if (@as(u64, @bitCast(u)) != @as(u64, @bitCast(v))) {
                same_x = false;
                break;
            }
        }
    }
    if (GuardedClock.upstreamMutated(options.clock) or !winner.proof.matches(m) or !same_x) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (stats) |s| s.compiled += 1;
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
        error.InexactConversion,
        => true,
        else => false,
    };
}

/// Atomic batch separator over all rows of `m` at fractional LP point `lp.x`:
/// - Snapshots `m` before any `Clock.now` callback;
/// - Stages owned, independently `MirProof.verify`-checked cut rows (`terms <= rhs`);
/// - Reserves capacity on `m.constraints` before checking `sameModel(&snapshot, m)`
///   after the final `Clock.now` observation;
/// - Commits all staged cuts without allocating or invoking callbacks (on OOM or
///   source drift, appends zero cuts!).
pub fn separate(
    m: *model.Model,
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
    if (lp.status != .optimal or lp.x.len != m.variables.items.len) {
        stats.rejected_source += 1;
        return 0;
    }
    var snapshot = m.clone(m.allocator) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer snapshot.deinit();

    const x_snap = m.allocator.dupe(f64, lp.x) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer m.allocator.free(x_snap);

    validateLinearModel(&snapshot) catch {
        stats.rejected_source += 1;
        return 0;
    };
    if (!sameModel(&snapshot, &lp.source)) {
        stats.rejected_source += 1;
        return 0;
    }

    const batch_start = stamp(options);
    var pending: std.ArrayList(model.Row) = .empty;
    defer {
        for (pending.items) |r| m.allocator.free(r.terms);
        pending.deinit(m.allocator);
    }

    const signs = [_]RowSign{ .upper, .lower };
    row_scan: for (0..snapshot.constraints.items.len) |r_idx| {
        for (signs) |sgn| {
            if (pending.items.len >= limit) break :row_scan;
            if (budgetExceeded(options, batch_start)) {
                stats.stopped_budget += 1;
                break :row_scan;
            }
            const r = snapshot.constraints.items[r_idx];
            const bnd = if (sgn == .upper) r.upper else r.lower;
            if (!std.math.isFinite(bnd)) continue;

            var row_opts = options;
            if (row_opts.max_coeff_mag == null) row_opts.max_coeff_mag = options.max_separate_coeff;
            var proof = deriveRow(m.allocator, &snapshot, r_idx, sgn, x_snap, row_opts, stats) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (isIgnorableSkip(err)) continue;
                return err;
            };
            defer proof.deinit();

            var duplicate = false;
            for (pending.items) |prev| {
                if (prev.upper == proof.rhs and prev.terms.len == proof.terms.len) {
                    var same_terms = true;
                    for (prev.terms, proof.terms) |pt, qt| {
                        if (pt.variable != qt.variable or pt.coefficient != qt.coefficient) {
                            same_terms = false;
                            break;
                        }
                    }
                    if (same_terms) {
                        duplicate = true;
                        break;
                    }
                }
            }
            if (duplicate) continue;

            try pending.append(m.allocator, .{
                .terms = proof.terms,
                .lower = -model.inf,
                .upper = proof.rhs,
            });
            proof.terms = &.{};
        }
    }

    // Reserve capacity BEFORE the final `Clock.now` + source-match check so committing
    // cannot invoke allocator or clock callbacks.
    try m.constraints.ensureUnusedCapacity(m.allocator, pending.items.len);
    _ = stamp(options);
    var same_x = x_snap.len == lp.x.len;
    if (same_x) {
        for (x_snap, lp.x) |u, v| {
            if (@as(u64, @bitCast(u)) != @as(u64, @bitCast(v))) {
                same_x = false;
                break;
            }
        }
    }
    if (GuardedClock.upstreamMutated(options.clock) or !sameModel(&snapshot, m) or !sameModel(&snapshot, &lp.source) or !same_x) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    const admitted = pending.items.len;
    m.constraints.appendSliceAssumeCapacity(pending.items);
    pending.clearRetainingCapacity();
    stats.admitted += admitted;
    return admitted;
}
