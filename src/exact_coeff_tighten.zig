//! Checked exact-rational 0-1 coefficient tightening (`extremum.exact_coeff_tighten`).
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Converts any finite one-sided or two-sided source row side into canonical `<=`
//!   form `sum_{i=0}^{n-1} c_i x_i <= beta` (`RowSign.upper` from `row.upper`, or
//!   `RowSign.lower` via `-sum a_i x_i <= -row.lower`).
//! - Computes the exact upper activity `U_row = max_{l <= x <= u} sum c_i x_i` over
//!   exact effective bounds (inward `ceilInt`/`floorInt` for integers, `[0, 1]`
//!   clamping for `.binary`, exact dyadic `fromF64` for continuous), failing closed
//!   cleanly whenever any active variable lacks the required finite bound (`+inf`
//!   activity), bounds are inconsistent, or checked `i128` arithmetic overflows.
//! - For every non-redundant row (`U_row > beta`, surplus `s = U_row - beta > 0`)
//!   and every unfixed 0-1 binary (or 0-1 integer) variable `x_j in {0, 1}`:
//!   - If `c_j > 0` and `U_row - c_j < beta`:
//!       `delta = beta - (U_row - c_j) > 0`,
//!       `c_j' = c_j - delta = U_row - beta` (`0 < c_j' < c_j`),
//!       `beta' = beta - delta = U_row - c_j < beta`.
//!       Valid on `x_j = 0` (`S(x) <= U_{-j} = beta'`) and on `x_j = 1`
//!       (`c_j' + S(x) = (c_j + S(x)) - delta <= beta - delta = beta'`).
//!   - If `c_j < 0` and `U_row < beta - c_j` (equivalently `|c_j| > U_row - beta`):
//!       `delta = (beta - c_j) - U_row > 0`,
//!       `c_j' = c_j + delta = beta - U_row` (`c_j < c_j' < 0`),
//!       `beta' = beta` (unchanged).
//!       Valid on `x_j = 0` (`S(x) <= beta`) and on `x_j = 1`
//!       (`c_j' + S(x) <= (beta - U_row) + U_row = beta`).
//! - Emits self-contained `CoeffTightenProof` (`verify`, `matches`, `deinit`)
//!   proving every step algebraically on both `x_j = 0` and `x_j = 1` with lossless
//!   binary64 round-trip and zero dropped terms, pre-callback snapshots with
//!   `Clock.now` source-mutation rejection (`error.SourceMutated`), and OOM-atomic
//!   in-place commitment (`tightenInPlace`).
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const rp = @import("rational_presolve.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source changes during callbacks fail closed with `error.SourceMutated`.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const RowSign = enum {
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const Status = enum {
    unchanged,
    tightened,
};

pub const Options = struct {
    /// Maximum number of tightened row sides to emit in `tighten` / `tightenInPlace` (`0` = unlimited).
    max_rows: usize = 0,
    /// Also tighten general `.integer` variables whose effective integer domain is `[0, 1]`.
    include_zero_one_integers: bool = true,
    /// Optional cap on exact numerator/denominator magnitude of tightened coefficients and RHS.
    max_coeff_mag: ?u128 = null,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    attempted: usize = 0,
    rows_scanned: usize = 0,
    rows_tightened: usize = 0,
    rows_replaced: usize = 0,
    rows_appended: usize = 0,
    coefficients_tightened: usize = 0,
    positive_tightened: usize = 0,
    negative_tightened: usize = 0,
    redundant_rows_skipped: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    derive_ns: u64 = 0,
    verify_ns: u64 = 0,
};

pub const TightenStep = struct {
    variable: usize,
    row_upper_activity: R,
    old_coeff: R,
    new_coeff: R,
    delta: R,
    old_rhs: R,
    new_rhs: R,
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
    has_hi: bool,
    hi: R,
    is_zero_one: bool,
};

fn effectiveVarBounds(v: model.Variable) !EffectiveVarBounds {
    if (v.kind == .continuous) {
        const has_lo = std.math.isFinite(v.lower);
        const has_hi = std.math.isFinite(v.upper);
        const lo = if (has_lo) try R.fromF64(v.lower) else R.zero;
        const hi = if (has_hi) try R.fromF64(v.upper) else R.zero;
        if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
        return .{ .has_lo = has_lo, .lo = lo, .has_hi = has_hi, .hi = hi, .is_zero_one = false };
    }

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
    if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
    const is_01 = has_lo and has_hi and lo.num == 0 and lo.den == 1 and hi.num == 1 and hi.den == 1;
    return .{ .has_lo = has_lo, .lo = lo, .has_hi = has_hi, .hi = hi, .is_zero_one = is_01 };
}

fn exactF64RoundTrip(q: R) !f64 {
    const f = try q.toF64Exact();
    const rt = try R.fromF64(f);
    if (!try rt.eql(q)) return error.InexactConversion;
    return f;
}

fn withinCoeffMag(q: R, cap: ?u128) !bool {
    const lim = cap orelse return true;
    const nm = try magnitude(q.num);
    const dm: u128 = @intCast(q.den);
    return nm <= lim and dm <= lim;
}

fn computeUpperActivity(coeffs: []const R, eb: []const EffectiveVarBounds) !R {
    var u_row = R.zero;
    for (coeffs, eb) |c, b| {
        if (c.isZero()) continue;
        if (c.num > 0) {
            if (!b.has_hi) return error.UnboundedActivity;
            if (!b.hi.isZero()) u_row = try u_row.add(try c.mul(b.hi));
        } else {
            if (!b.has_lo) return error.UnboundedActivity;
            if (!b.lo.isZero()) u_row = try u_row.add(try c.mul(b.lo));
        }
    }
    return u_row;
}

/// Self-contained certificate proving that tightening 0-1 coefficients on
/// `(source_row, sign)` of `source` yields the canonical `<=` inequality
/// `sum_{t in terms} t.coefficient * x_{t.variable} <= rhs`, valid on BOTH
/// `x_j = 0` and `x_j = 1` for every MILP-feasible point of `source`.
pub const CoeffTightenProof = struct {
    allocator: Allocator,
    source: model.Model,
    source_row: usize,
    sign: RowSign,
    steps: []TightenStep,
    source_coeffs: []R,
    source_rhs: R,
    tightened_coeffs: []R,
    tightened_rhs: R,
    terms: []model.Term,
    rhs: f64,

    pub fn deinit(p: *CoeffTightenProof) void {
        p.source.deinit();
        p.allocator.free(p.steps);
        p.allocator.free(p.source_coeffs);
        p.allocator.free(p.tightened_coeffs);
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const CoeffTightenProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently re-verifies every tightening step in checked exact arithmetic:
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. `(source_row, sign)` matches `source_coeffs` and finite `source_rhs`;
    /// 3. Every active variable has consistent effective bounds and finite upper
    ///    activity contribution;
    /// 4. Each step `t` in `steps` tightens an unfixed 0-1 variable `x_j in {0, 1}`
    ///    on a non-redundant row (`U_row > rhs`), proving validity on BOTH `x_j = 0`
    ///    and `x_j = 1` with `delta > 0` and strictly smaller `|new_coeff| < |old_coeff|`;
    /// 5. Final `(tightened_coeffs, tightened_rhs)` equals the replayed state and is
    ///    stored losslessly in binary64 (`terms`, `rhs`) with zero dropped terms and
    ///    exact canonical shift representability when all model lower bounds are finite.
    pub fn verify(p: *const CoeffTightenProof, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        if (n == 0 or p.source_row >= m.constraints.items.len or p.steps.len == 0) return false;
        if (p.source_coeffs.len != n or p.tightened_coeffs.len != n) return false;
        if (!p.source_rhs.valid() or !p.tightened_rhs.valid()) return false;

        const row = m.constraints.items[p.source_row];
        const raw_bound = if (p.sign == .upper) row.upper else row.lower;
        if (!std.math.isFinite(raw_bound)) return false;
        var rhs_cur = R.fromF64(raw_bound) catch return false;
        if (p.sign == .lower) rhs_cur = try rhs_cur.neg();
        if (!try p.source_rhs.eql(rhs_cur)) return false;

        var c_stack: [64]R = undefined;
        var c_heap: ?[]R = null;
        defer if (c_heap) |ch| p.allocator.free(ch);
        const c_cur: []R = if (n <= c_stack.len) c_stack[0..n] else blk: {
            const s = try p.allocator.alloc(R, n);
            c_heap = s;
            break :blk s;
        };
        @memset(c_cur, R.zero);

        for (row.terms) |t| {
            if (t.variable >= n) return false;
            var cf = R.fromF64(t.coefficient) catch return false;
            if (p.sign == .lower) cf = try cf.neg();
            c_cur[t.variable] = try c_cur[t.variable].add(cf);
        }
        for (0..n) |j| {
            if (!p.source_coeffs[j].valid() or !try p.source_coeffs[j].eql(c_cur[j])) return false;
        }

        var eb_stack: [64]EffectiveVarBounds = undefined;
        var eb_heap: ?[]EffectiveVarBounds = null;
        defer if (eb_heap) |eh| p.allocator.free(eh);
        const eb: []EffectiveVarBounds = if (n <= eb_stack.len) eb_stack[0..n] else blk: {
            const s = try p.allocator.alloc(EffectiveVarBounds, n);
            eb_heap = s;
            break :blk s;
        };
        for (m.variables.items, 0..) |mv, j| {
            if (c_cur[j].isZero()) {
                eb[j] = .{ .has_lo = false, .lo = R.zero, .has_hi = false, .hi = R.zero, .is_zero_one = false };
            } else {
                eb[j] = effectiveVarBounds(mv) catch return false;
            }
        }

        for (p.steps) |st| {
            if (st.variable >= n) return false;
            if (!st.row_upper_activity.valid() or !st.old_coeff.valid() or !st.new_coeff.valid() or !st.delta.valid() or !st.old_rhs.valid() or !st.new_rhs.valid()) return false;
            if (st.delta.num <= 0) return false;

            const j = st.variable;
            const mv = m.variables.items[j];
            if (mv.kind == .continuous or !eb[j].is_zero_one) return false;
            if (c_cur[j].isZero()) return false;
            if (!try c_cur[j].eql(st.old_coeff) or !try rhs_cur.eql(st.old_rhs)) return false;

            const u_row = computeUpperActivity(c_cur, eb) catch return false;
            if (!try u_row.eql(st.row_upper_activity)) return false;
            if (!rationalLess(rhs_cur, u_row)) return false;

            if (c_cur[j].num > 0) {
                const u_other = try u_row.sub(c_cur[j]);
                if (!rationalLess(u_other, rhs_cur)) return false;
                const exp_delta = try rhs_cur.sub(u_other);
                const exp_new_c = try c_cur[j].sub(exp_delta);
                const exp_new_b = try rhs_cur.sub(exp_delta);
                if (!try st.delta.eql(exp_delta)) return false;
                if (!try st.new_coeff.eql(exp_new_c)) return false;
                if (!try st.new_rhs.eql(exp_new_b)) return false;
                if (st.new_coeff.num <= 0 or !rationalLess(st.new_coeff, st.old_coeff)) return false;
                // Dual-face check: x_j = 0 (`u_other <= new_rhs`) and x_j = 1 (`old_c - new_c == old_rhs - new_rhs`).
                if (!rationalLessEq(u_other, st.new_rhs)) return false;
                const dc = try st.old_coeff.sub(st.new_coeff);
                const db = try st.old_rhs.sub(st.new_rhs);
                if (!try dc.eql(db)) return false;
            } else {
                // c_cur[j] < 0
                const u_other = u_row;
                const rhs_at_one = try rhs_cur.sub(c_cur[j]);
                if (!rationalLess(u_other, rhs_at_one)) return false;
                const exp_delta = try rhs_at_one.sub(u_other);
                const exp_new_c = try c_cur[j].add(exp_delta);
                if (!try st.delta.eql(exp_delta)) return false;
                if (!try st.new_coeff.eql(exp_new_c)) return false;
                if (!try st.new_rhs.eql(rhs_cur)) return false;
                if (st.new_coeff.num >= 0 or !rationalLess(st.old_coeff, st.new_coeff)) return false;
                // Dual-face check: x_j = 0 (`new_rhs == old_rhs`) and x_j = 1 (`new_coeff + u_other <= new_rhs`).
                if (!try st.new_rhs.eql(st.old_rhs)) return false;
                if (!rationalLessEq(try st.new_coeff.add(u_other), st.new_rhs)) return false;
            }

            c_cur[j] = st.new_coeff;
            rhs_cur = st.new_rhs;
        }

        for (0..n) |j| {
            if (!p.tightened_coeffs[j].valid() or !try p.tightened_coeffs[j].eql(c_cur[j])) return false;
        }
        if (!try p.tightened_rhs.eql(rhs_cur)) return false;

        // Lossless binary64 round-trip with zero dropped nonzero terms.
        if (!std.math.isFinite(p.rhs)) return false;
        const rhs_rt = R.fromF64(p.rhs) catch return false;
        if (!try rhs_rt.eql(p.tightened_rhs)) return false;

        var cursor: usize = 0;
        for (c_cur, 0..) |cq, j| if (!cq.isZero()) {
            if (cursor >= p.terms.len or p.terms[cursor].variable != j) return false;
            const cf = p.terms[cursor].coefficient;
            if (!std.math.isFinite(cf)) return false;
            const cf_rt = R.fromF64(cf) catch return false;
            if (!try cf_rt.eql(cq)) return false;
            cursor += 1;
        };
        if (cursor != p.terms.len or p.terms.len == 0) return false;

        // Canonical shift exactness when all model lower bounds are finite.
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

fn rowTermsEqual(a: []const model.Term, b: []const model.Term) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
    }
    return true;
}

fn isOneSidedUpper(r: model.Row) bool {
    return !std.math.isFinite(r.lower) and std.math.isFinite(r.upper);
}

fn isOneSidedLower(r: model.Row) bool {
    return std.math.isFinite(r.lower) and !std.math.isFinite(r.upper);
}

fn deriveRowFromSnapshot(
    g: Allocator,
    source: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    options: Options,
    stats: ?*Stats,
) !CoeffTightenProof {
    @setFloatMode(.strict);
    if (stats) |s| s.rows_scanned += 1;

    try validateLinearModel(source);
    const n = source.variables.items.len;
    if (n == 0 or row_idx >= source.constraints.items.len) return error.DimensionMismatch;

    const row = source.constraints.items[row_idx];
    const raw_bound = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw_bound)) {
        if (stats) |s| s.skipped_unbounded += 1;
        return error.InfiniteRowBound;
    }
    var rhs_orig = R.fromF64(raw_bound) catch |err| {
        if (stats) |s| s.skipped_domain += 1;
        return err;
    };
    if (sign == .lower) rhs_orig = rhs_orig.neg() catch |err| {
        if (stats) |s| s.skipped_domain += 1;
        return err;
    };
    noteRational(stats, rhs_orig);

    const src_coeffs = try g.alloc(R, n);
    var src_coeffs_owned = true;
    errdefer if (src_coeffs_owned) g.free(src_coeffs);
    @memset(src_coeffs, R.zero);

    for (row.terms) |t| {
        var cf = R.fromF64(t.coefficient) catch |err| {
            if (stats) |s| s.skipped_domain += 1;
            return err;
        };
        if (sign == .lower) cf = cf.neg() catch |err| {
            if (stats) |s| s.skipped_domain += 1;
            return err;
        };
        src_coeffs[t.variable] = src_coeffs[t.variable].add(cf) catch |err| {
            if (stats) |s| s.skipped_domain += 1;
            return err;
        };
        noteRational(stats, src_coeffs[t.variable]);
    }

    const eb = try g.alloc(EffectiveVarBounds, n);
    defer g.free(eb);
    var has_candidate_01 = false;
    for (source.variables.items, 0..) |mv, j| {
        if (src_coeffs[j].isZero()) {
            eb[j] = .{ .has_lo = false, .lo = R.zero, .has_hi = false, .hi = R.zero, .is_zero_one = false };
            continue;
        }
        eb[j] = effectiveVarBounds(mv) catch |err| {
            if (stats) |s| s.skipped_domain += 1;
            return err;
        };
        if (eb[j].is_zero_one and (mv.kind == .binary or options.include_zero_one_integers)) {
            has_candidate_01 = true;
        }
    }
    if (!has_candidate_01) return error.NoTightening;

    const cur_coeffs = try g.dupe(R, src_coeffs);
    var cur_coeffs_owned = true;
    errdefer if (cur_coeffs_owned) g.free(cur_coeffs);

    var rhs_cur = rhs_orig;
    var u_row = computeUpperActivity(cur_coeffs, eb) catch |err| {
        if (stats) |s| {
            if (err == error.UnboundedActivity) s.skipped_unbounded += 1 else s.skipped_domain += 1;
        }
        return err;
    };
    noteRational(stats, u_row);

    if (!rationalLess(rhs_cur, u_row)) {
        if (stats) |s| s.redundant_rows_skipped += 1;
        return error.NoTightening;
    }

    var steps: std.ArrayList(TightenStep) = .empty;
    defer steps.deinit(g);

    var saw_float_skip = false;
    var saw_domain_skip = false;

    for (source.variables.items, 0..) |mv, j| {
        const cj = cur_coeffs[j];
        if (cj.isZero() or !eb[j].is_zero_one) continue;
        if (mv.kind != .binary and !options.include_zero_one_integers) continue;

        if (cj.num > 0) {
            const u_other = u_row.sub(cj) catch {
                saw_domain_skip = true;
                continue;
            };
            if (!rationalLess(u_other, rhs_cur)) continue;
            const delta = rhs_cur.sub(u_other) catch {
                saw_domain_skip = true;
                continue;
            };
            const new_c = cj.sub(delta) catch {
                saw_domain_skip = true;
                continue;
            };
            const new_b = rhs_cur.sub(delta) catch {
                saw_domain_skip = true;
                continue;
            };
            if (new_c.num <= 0 or !rationalLess(new_c, cj)) continue;
            if (!(withinCoeffMag(new_c, options.max_coeff_mag) catch false) or !(withinCoeffMag(new_b, options.max_coeff_mag) catch false)) {
                saw_float_skip = true;
                continue;
            }
            _ = exactF64RoundTrip(new_c) catch {
                saw_float_skip = true;
                continue;
            };
            _ = exactF64RoundTrip(new_b) catch {
                saw_float_skip = true;
                continue;
            };
            const next_u = u_row.sub(delta) catch {
                saw_domain_skip = true;
                continue;
            };
            try steps.append(g, .{
                .variable = j,
                .row_upper_activity = u_row,
                .old_coeff = cj,
                .new_coeff = new_c,
                .delta = delta,
                .old_rhs = rhs_cur,
                .new_rhs = new_b,
            });
            noteRational(stats, delta);
            noteRational(stats, new_c);
            noteRational(stats, new_b);
            cur_coeffs[j] = new_c;
            rhs_cur = new_b;
            u_row = next_u;
        } else {
            // cj < 0
            const rhs_at_one = rhs_cur.sub(cj) catch {
                saw_domain_skip = true;
                continue;
            };
            if (!rationalLess(u_row, rhs_at_one)) continue;
            const delta = rhs_at_one.sub(u_row) catch {
                saw_domain_skip = true;
                continue;
            };
            const new_c = cj.add(delta) catch {
                saw_domain_skip = true;
                continue;
            };
            if (new_c.num >= 0 or !rationalLess(cj, new_c)) continue;
            if (!(withinCoeffMag(new_c, options.max_coeff_mag) catch false)) {
                saw_float_skip = true;
                continue;
            }
            _ = exactF64RoundTrip(new_c) catch {
                saw_float_skip = true;
                continue;
            };
            try steps.append(g, .{
                .variable = j,
                .row_upper_activity = u_row,
                .old_coeff = cj,
                .new_coeff = new_c,
                .delta = delta,
                .old_rhs = rhs_cur,
                .new_rhs = rhs_cur,
            });
            noteRational(stats, delta);
            noteRational(stats, new_c);
            cur_coeffs[j] = new_c;
        }
    }

    if (steps.items.len == 0) {
        if (stats) |s| {
            if (saw_float_skip) s.skipped_float += 1 else if (saw_domain_skip) s.skipped_domain += 1;
        }
        return if (saw_float_skip) error.InexactConversion else if (saw_domain_skip) error.Overflow else error.NoTightening;
    }

    // Build lossless binary64 terms & RHS with zero dropped nonzero terms.
    var term_list: std.ArrayList(model.Term) = .empty;
    defer term_list.deinit(g);
    for (cur_coeffs, 0..) |cq, j| if (!cq.isZero()) {
        const cf = exactF64RoundTrip(cq) catch |err| {
            if (stats) |s| s.skipped_float += 1;
            return err;
        };
        try term_list.append(g, .{ .variable = j, .coefficient = cf });
    };
    const rhs_f64 = exactF64RoundTrip(rhs_cur) catch |err| {
        if (stats) |s| s.skipped_float += 1;
        return err;
    };

    var all_finite_lo = true;
    for (source.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
        all_finite_lo = false;
        break;
    };
    if (all_finite_lo) {
        var shifted = cert.Sum{};
        shifted.add(rhs_f64, 1);
        for (term_list.items) |t| shifted.add(-t.coefficient, source.variables.items[t.variable].lower);
        if (shifted.exactValue() == null) {
            if (stats) |s| s.skipped_float += 1;
            return error.InexactConversion;
        }
    }

    const terms_owned = try term_list.toOwnedSlice(g);
    var terms_owned_flag = true;
    errdefer if (terms_owned_flag) g.free(terms_owned);

    const steps_owned = try steps.toOwnedSlice(g);
    var steps_owned_flag = true;
    errdefer if (steps_owned_flag) g.free(steps_owned);

    var src_clone = try source.clone(g);
    var src_clone_owned = true;
    errdefer if (src_clone_owned) src_clone.deinit();

    var proof = CoeffTightenProof{
        .allocator = g,
        .source = src_clone,
        .source_row = row_idx,
        .sign = sign,
        .steps = steps_owned,
        .source_coeffs = src_coeffs,
        .source_rhs = rhs_orig,
        .tightened_coeffs = cur_coeffs,
        .tightened_rhs = rhs_cur,
        .terms = terms_owned,
        .rhs = rhs_f64,
    };
    src_clone_owned = false;
    src_coeffs_owned = false;
    cur_coeffs_owned = false;
    terms_owned_flag = false;
    steps_owned_flag = false;
    errdefer proof.deinit();

    const v_start = stamp(options);
    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidCoeffTightenProof;

    return proof;
}

/// Derive and independently verify a `CoeffTightenProof` for `(row_idx, sign)` on `m`.
/// Clones `m` before any `Clock.now` callback and fails closed with `error.SourceMutated`
/// if `m` changes during callback execution.
pub fn deriveRow(
    g: Allocator,
    m: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    options: Options,
    stats: ?*Stats,
) !CoeffTightenProof {
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    var snapshot = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer snapshot.deinit();

    const start = stamp(options);
    var proof = deriveRowFromSnapshot(g, &snapshot, row_idx, sign, options, stats) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            if (err == error.NotLinear or err == error.NonFinite or err == error.InvalidBounds or err == error.InvalidTerm or err == error.DimensionMismatch) {
                s.rejected_source += 1;
            }
        }
        return err;
    };
    errdefer proof.deinit();
    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    if (GuardedClock.upstreamMutated(options.clock) or !proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.rows_tightened += 1;
        s.coefficients_tightened += proof.steps.len;
        for (proof.steps) |st| {
            if (st.old_coeff.num > 0) s.positive_tightened += 1 else s.negative_tightened += 1;
        }
    }
    return proof;
}

/// Whole-model coefficient tightening result with self-contained proofs for every
/// tightened row side.
pub const Result = struct {
    allocator: Allocator,
    source: model.Model,
    tightened: model.Model,
    proofs: []CoeffTightenProof,
    status: Status,
    rows_tightened: usize = 0,
    rows_replaced: usize = 0,
    rows_appended: usize = 0,
    coefficients_tightened: usize = 0,

    pub fn deinit(r: *Result) void {
        for (r.proofs) |*p| p.deinit();
        r.allocator.free(r.proofs);
        r.tightened.deinit();
        r.source.deinit();
        r.* = undefined;
    }

    pub fn matches(r: *const Result, m: *const model.Model) bool {
        return sameModel(&r.source, m);
    }

    /// Independently re-verifies every `CoeffTightenProof` against live `m` and
    /// confirms `tightened` is the exact deterministic result of applying those proofs
    /// (in-place replacement on one-sided rows, appended `<=` rows on two-sided rows).
    pub fn verify(r: *const Result, m: *const model.Model) !bool {
        if (!r.matches(m)) return false;
        validateLinearModel(m) catch return false;
        validateLinearModel(&r.tightened) catch return false;

        if (r.tightened.variables.items.len != m.variables.items.len or
            r.tightened.objective_offset != m.objective_offset or
            r.tightened.objective_sense != m.objective_sense)
        {
            return false;
        }
        for (m.variables.items, r.tightened.variables.items) |sv, tv| {
            if (sv.lower != tv.lower or sv.upper != tv.upper or sv.cost != tv.cost or sv.kind != tv.kind) return false;
        }

        if (r.proofs.len != r.rows_tightened or r.rows_replaced + r.rows_appended != r.rows_tightened) return false;
        switch (r.status) {
            .unchanged => if (r.proofs.len != 0) return false,
            .tightened => if (r.proofs.len == 0) return false,
        }

        const orig_m = m.constraints.items.len;
        if (r.tightened.constraints.items.len != orig_m + r.rows_appended) return false;

        var total_steps: usize = 0;
        var seen_replaced = try r.allocator.alloc(bool, orig_m);
        defer r.allocator.free(seen_replaced);
        @memset(seen_replaced, false);

        var append_cursor: usize = orig_m;
        var replaced_count: usize = 0;
        var appended_count: usize = 0;

        for (r.proofs, 0..) |*p, idx| {
            if (!try p.verify(m)) return false;
            for (r.proofs[0..idx]) |*prev| {
                if (prev.source_row == p.source_row and prev.sign == p.sign) return false;
            }
            total_steps += p.steps.len;
            const orig_row = m.constraints.items[p.source_row];
            if (p.sign == .upper and isOneSidedUpper(orig_row)) {
                if (seen_replaced[p.source_row]) return false;
                seen_replaced[p.source_row] = true;
                const tr = r.tightened.constraints.items[p.source_row];
                if (std.math.isFinite(tr.lower) or tr.upper != p.rhs or !rowTermsEqual(tr.terms, p.terms)) return false;
                replaced_count += 1;
            } else if (p.sign == .lower and isOneSidedLower(orig_row)) {
                if (seen_replaced[p.source_row]) return false;
                seen_replaced[p.source_row] = true;
                const tr = r.tightened.constraints.items[p.source_row];
                if (std.math.isFinite(tr.upper) or tr.lower != -p.rhs or tr.terms.len != p.terms.len) return false;
                for (tr.terms, p.terms) |tt, pt| {
                    if (tt.variable != pt.variable or tt.coefficient != -pt.coefficient) return false;
                }
                replaced_count += 1;
            } else {
                if (append_cursor >= r.tightened.constraints.items.len) return false;
                const tr = r.tightened.constraints.items[append_cursor];
                if (std.math.isFinite(tr.lower) or tr.upper != p.rhs or !rowTermsEqual(tr.terms, p.terms)) return false;
                append_cursor += 1;
                appended_count += 1;
            }
        }
        if (total_steps != r.coefficients_tightened or replaced_count != r.rows_replaced or appended_count != r.rows_appended or append_cursor != r.tightened.constraints.items.len) {
            return false;
        }
        for (0..orig_m) |i| if (!seen_replaced[i]) {
            const sr = m.constraints.items[i];
            const tr = r.tightened.constraints.items[i];
            if (sr.lower != tr.lower or sr.upper != tr.upper or !rowTermsEqual(sr.terms, tr.terms)) return false;
        };
        return true;
    }
};

fn isIgnorableSkip(err: anyerror) bool {
    return switch (err) {
        error.NoTightening,
        error.InfiniteRowBound,
        error.UnboundedActivity,
        error.InfeasibleBounds,
        error.Overflow,
        error.UnrepresentableDyadic,
        error.InexactConversion,
        => true,
        else => false,
    };
}

/// Derive and verify exact 0-1 coefficient tightening across all constraint rows of `m`,
/// returning an owned `Result` containing `tightened` and self-contained `CoeffTightenProof`s.
/// One-sided rows (`<= U` or `>= L`) are strengthened in-place inside `tightened`; two-sided
/// ranged/equality rows preserve their original constraint and append tightened `<=` rows.
pub fn tighten(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !Result {
    if (stats) |s| s.attempted += 1;
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    var source_owned = true;
    errdefer if (source_owned) source.deinit();

    const start = stamp(options);
    validateLinearModel(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };

    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        var unchanged = try source.clone(g);
        errdefer unchanged.deinit();
        const proofs = try g.alloc(CoeffTightenProof, 0);
        source_owned = false;
        if (stats) |s| s.stopped_budget += 1;
        return .{ .allocator = g, .source = source, .tightened = unchanged, .proofs = proofs, .status = .unchanged };
    }
    var tightened = source.clone(g) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    var tightened_owned = true;
    errdefer if (tightened_owned) tightened.deinit();

    var proofs: std.ArrayList(CoeffTightenProof) = .empty;
    defer {
        for (proofs.items) |*p| p.deinit();
        proofs.deinit(g);
    }

    var rows_replaced: usize = 0;
    var rows_appended: usize = 0;
    var coeffs_tightened: usize = 0;

    const signs = [_]RowSign{ .upper, .lower };
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
    } else row_loop: for (0..source.constraints.items.len) |r_idx| {
        const orig_row = source.constraints.items[r_idx];
        for (signs) |sgn| {
            if (options.max_rows > 0 and proofs.items.len >= options.max_rows) {
                if (stats) |s| s.stopped_budget += 1;
                break :row_loop;
            }
            if (budgetExceeded(options, start)) {
                if (stats) |s| s.stopped_budget += 1;
                break :row_loop;
            }
            const bnd = if (sgn == .upper) orig_row.upper else orig_row.lower;
            if (!std.math.isFinite(bnd)) continue;

            var proof = deriveRowFromSnapshot(g, &source, r_idx, sgn, options, stats) catch |err| {
                if (err == error.OutOfMemory) {
                    if (stats) |s| s.derive_ns +|= elapsed(options, start);
                    return err;
                }
                if (isIgnorableSkip(err)) continue;
                if (stats) |s| s.derive_ns +|= elapsed(options, start);
                return err;
            };
            var proof_owned = true;
            errdefer if (proof_owned) proof.deinit();

            // Apply to `tightened` model.
            if (sgn == .upper and isOneSidedUpper(orig_row)) {
                const new_terms = try g.dupe(model.Term, proof.terms);
                g.free(tightened.constraints.items[r_idx].terms);
                tightened.constraints.items[r_idx].terms = new_terms;
                tightened.constraints.items[r_idx].upper = proof.rhs;
                rows_replaced += 1;
            } else if (sgn == .lower and isOneSidedLower(orig_row)) {
                const new_terms = try g.alloc(model.Term, proof.terms.len);
                for (new_terms, proof.terms) |*dst, src_t| {
                    dst.* = .{ .variable = src_t.variable, .coefficient = if (src_t.coefficient == 0) 0 else -src_t.coefficient };
                }
                g.free(tightened.constraints.items[r_idx].terms);
                tightened.constraints.items[r_idx].terms = new_terms;
                tightened.constraints.items[r_idx].lower = if (proof.rhs == 0) 0 else -proof.rhs;
                rows_replaced += 1;
            } else {
                // Two-sided row: preserve original constraint and append canonical `<=` row.
                var dup = false;
                for (tightened.constraints.items[source.constraints.items.len..]) |prev| {
                    if (!std.math.isFinite(prev.lower) and prev.upper == proof.rhs and rowTermsEqual(prev.terms, proof.terms)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    proof.deinit();
                    proof_owned = false;
                    continue;
                }
                const new_terms = try g.dupe(model.Term, proof.terms);
                errdefer g.free(new_terms);
                try tightened.constraints.append(g, .{
                    .terms = new_terms,
                    .lower = -model.inf,
                    .upper = proof.rhs,
                });
                rows_appended += 1;
            }

            coeffs_tightened += proof.steps.len;
            try proofs.append(g, proof);
            proof_owned = false;
        }
    }

    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    const proofs_owned = try proofs.toOwnedSlice(g);
    var proofs_owned_flag = true;
    errdefer if (proofs_owned_flag) {
        for (proofs_owned) |*p| p.deinit();
        g.free(proofs_owned);
    };

    var res = Result{
        .allocator = g,
        .source = source,
        .tightened = tightened,
        .proofs = proofs_owned,
        .status = if (proofs_owned.len > 0) .tightened else .unchanged,
        .rows_tightened = proofs_owned.len,
        .rows_replaced = rows_replaced,
        .rows_appended = rows_appended,
        .coefficients_tightened = coeffs_tightened,
    };
    source_owned = false;
    tightened_owned = false;
    proofs_owned_flag = false;
    errdefer res.deinit();

    const v_start = stamp(options);
    const ok = res.verify(&res.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidCoeffTightenProof;

    if (GuardedClock.upstreamMutated(options.clock) or !res.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (stats) |s| {
        s.rows_tightened += res.rows_tightened;
        s.rows_replaced += res.rows_replaced;
        s.rows_appended += res.rows_appended;
        s.coefficients_tightened += res.coefficients_tightened;
        for (res.proofs) |*p| {
            for (p.steps) |st| {
                if (st.old_coeff.num > 0) s.positive_tightened += 1 else s.negative_tightened += 1;
            }
        }
    }
    return res;
}

/// OOM-atomic in-place 0-1 coefficient tightening on `m`:
/// derives and verifies all `CoeffTightenProof`s on a pre-callback snapshot, stages
/// every replacement/appended row slice and reserves `m.constraints` capacity BEFORE
/// the final `sameModel` check, then commits with zero allocations and zero callbacks.
/// On OOM, `error.SourceMutated`, or `.unchanged`, `m` is 100% untouched.
pub fn tightenInPlace(
    m: *model.Model,
    options: Options,
    stats: ?*Stats,
) !Status {
    const g = m.allocator;
    var res = try tighten(g, m, options, stats);
    defer res.deinit();

    if (res.status == .unchanged) {
        if (!res.matches(m)) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return .unchanged;
    }

    const orig_m = res.source.constraints.items.len;
    const Replacement = struct { row_idx: usize, terms: []model.Term, lower: f64, upper: f64 };

    var replacements: std.ArrayList(Replacement) = .empty;
    defer {
        for (replacements.items) |rep| g.free(rep.terms);
        replacements.deinit(g);
    }
    var appended: std.ArrayList(model.Row) = .empty;
    defer {
        for (appended.items) |ar| g.free(ar.terms);
        appended.deinit(g);
    }

    for (res.proofs) |*p| {
        const orig_row = res.source.constraints.items[p.source_row];
        if (p.sign == .upper and isOneSidedUpper(orig_row)) {
            const terms_copy = try g.dupe(model.Term, p.terms);
            errdefer g.free(terms_copy);
            try replacements.append(g, .{
                .row_idx = p.source_row,
                .terms = terms_copy,
                .lower = -model.inf,
                .upper = p.rhs,
            });
        } else if (p.sign == .lower and isOneSidedLower(orig_row)) {
            const terms_copy = try g.alloc(model.Term, p.terms.len);
            errdefer g.free(terms_copy);
            for (terms_copy, p.terms) |*dst, src_t| {
                dst.* = .{ .variable = src_t.variable, .coefficient = if (src_t.coefficient == 0) 0 else -src_t.coefficient };
            }
            try replacements.append(g, .{
                .row_idx = p.source_row,
                .terms = terms_copy,
                .lower = if (p.rhs == 0) 0 else -p.rhs,
                .upper = model.inf,
            });
        } else {
            const terms_copy = try g.dupe(model.Term, p.terms);
            errdefer g.free(terms_copy);
            try appended.append(g, .{
                .terms = terms_copy,
                .lower = -model.inf,
                .upper = p.rhs,
            });
        }
    }

    // Reserve capacity BEFORE the final source-match check so commit cannot fail or allocate.
    try m.constraints.ensureUnusedCapacity(g, appended.items.len);
    if (!res.matches(m) or m.constraints.items.len != orig_m) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    // Non-allocating atomic commit.
    for (replacements.items) |*rep| {
        const old_terms = m.constraints.items[rep.row_idx].terms;
        m.constraints.items[rep.row_idx] = .{
            .terms = rep.terms,
            .lower = rep.lower,
            .upper = rep.upper,
        };
        rep.terms = old_terms; // Freed cleanly by `defer` above!
    }
    m.constraints.appendSliceAssumeCapacity(appended.items);
    appended.clearRetainingCapacity();
    return .tightened;
}
