//! Checked exact-rational variable-bound / implied-bound deduction, cut separation & propagation (`extremum.exact_implied_bounds`).
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Deduces exact binary-conditional variable bounds from linear model rows:
//!   - Upper (`BoundDir.upper`): `x_k <= bound_at_zero + (bound_at_one - bound_at_zero) * x_j`
//!   - Lower (`BoundDir.lower`): `x_k >= bound_at_zero + (bound_at_one - bound_at_zero) * x_j`
//!   for unfixed 0-1 variable `x_j in {0, 1}` and variable `x_k` (`k != j`, continuous,
//!   integer, or binary), failing closed cleanly on unbounded rest activities or `i128` overflow.
//! - Clears rational denominators via exact LCM/GCD to primitive `i128` integers (`gcd == 1`)
//!   with lossless binary64 round-trip (`toF64Exact` + `fromF64`) and zero dropped terms.
//! - Emits self-contained `ImpliedBoundProof`s (`verify`, `matches`, `deinit`) that:
//!   1. Tighten global bounds and fix binaries (`applyGlobalBounds`, inward exact integers /
//!      outward binary64 continuous bounds, zero feasible points excluded),
//!   2. Separate violated implied-bound / disaggregated VUB & VLB cuts (`separate`, `separateWithTable`),
//!   3. Propagate exact node-local bounds whenever binaries are fixed in B&B (`propagateNode`).
//! - Enforces upfront finite `lp.x` validation (`error.InvalidSourceLp`),
//!   pre/post-callback `Clock.now` source immutability (`error.SourceMutated`),
//!   guarded `errdefer` ownership transfers, and OOM-atomic commits.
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
    /// Derived from `row.upper` (`+1 * sum a_i x_i <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_i x_i <= -row.lower`).
    lower,
};

pub const BoundDir = enum {
    /// `x_k <= bound_at_zero + (bound_at_one - bound_at_zero) * x_j`.
    upper,
    /// `x_k >= bound_at_zero + (bound_at_one - bound_at_zero) * x_j`.
    lower,
};

pub const PropagationStatus = enum {
    unchanged,
    tightened,
    infeasible,
};

pub const Options = struct {
    /// Also include general `.integer` variables whose effective integer domain is `[0, 1]`.
    include_zero_one_integers: bool = true,
    /// Maximum number of implied-bound relations stored in `ImpliedBoundTable` (`0` = unlimited).
    max_relations: usize = 2048,
    /// Maximum implied-bound cuts added per separation round.
    max_cuts_per_round: usize = 16,
    /// Maximum total implied-bound cuts admitted across rounds by MILP driver.
    max_total_cuts: usize = 128,
    /// Optional cap on primitive integer coefficient/RHS magnitude for cut rows (`null` = unlimited).
    max_coeff_mag: ?u128 = 1 << 20,
    /// Minimum strict violation required to emit a cut row.
    min_violation: f64 = 1e-4,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    table_builds: usize = 0,
    rows_scanned: usize = 0,
    relations_derived: usize = 0,
    upper_relations: usize = 0,
    lower_relations: usize = 0,
    global_bounds_tightened: usize = 0,
    global_binaries_fixed: usize = 0,
    rounds: usize = 0,
    attempted: usize = 0,
    admitted: usize = 0,
    propagations: usize = 0,
    propagated_bounds: usize = 0,
    propagated_cutoffs: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    build_ns: u64 = 0,
    separate_ns: u64 = 0,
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

fn gcdU128(a_in: u128, b_in: u128) u128 {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const r = a % b;
        a = b;
        b = r;
    }
    return a;
}

fn lcmU128(a: u128, b: u128) !u128 {
    if (a == 0 or b == 0) return 0;
    const g = gcdU128(a, b);
    const q = a / g;
    const prod = @mulWithOverflow(q, b);
    if (prod[1] != 0) return error.Overflow;
    return prod[0];
}

fn u128ToI128(v: u128) !i128 {
    if (v > @as(u128, @intCast(std.math.maxInt(i128)))) return error.Overflow;
    return @intCast(v);
}

fn rationalLess(a: R, b: R) bool {
    const lhs: i256 = @as(i256, a.num) * @as(i256, b.den);
    const rhs: i256 = @as(i256, b.num) * @as(i256, a.den);
    return lhs < rhs;
}

fn rationalGreater(a: R, b: R) bool {
    return rationalLess(b, a);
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

fn isNodeRestrictionOf(base: *const model.Model, node: *const model.Model) bool {
    if (base.variables.items.len != node.variables.items.len or
        node.constraints.items.len < base.constraints.items.len or
        base.objective_offset != node.objective_offset or
        base.objective_sense != node.objective_sense or
        base.quadratic.items.len != 0 or node.quadratic.items.len != 0 or
        base.cones.items.len != 0 or node.cones.items.len != 0)
    {
        return false;
    }
    for (base.variables.items, node.variables.items) |bv, nv| {
        if (bv.cost != nv.cost or bv.kind != nv.kind) return false;
        if (std.math.isNan(nv.lower) or std.math.isNan(nv.upper)) return false;
        if (nv.lower < bv.lower or nv.upper > bv.upper) return false;
    }
    for (base.constraints.items, node.constraints.items[0..base.constraints.items.len]) |br, nr| {
        if (br.lower != nr.lower or br.upper != nr.upper or br.terms.len != nr.terms.len) return false;
        for (br.terms, nr.terms) |u, v| {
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
    has_lo: bool = false,
    has_hi: bool = false,
    lo: R = R.zero,
    hi: R = R.zero,
    is_zero_one: bool = false,
    is_integer: bool = false,
};

fn effectiveBoundsForVar(v: model.Variable, include_zero_one_integers: bool) !EffectiveVarBounds {
    var has_lo = false;
    var has_hi = false;
    var lo = R.zero;
    var hi = R.zero;
    const is_integer = v.kind != .continuous;

    if (v.kind == .binary) {
        has_lo = true;
        has_hi = true;
        lo = R.zero;
        hi = R.one;
        if (std.math.isFinite(v.lower)) {
            const c = try rp.ceilInt(try R.fromF64(v.lower));
            if (rationalGreater(c, lo)) lo = c;
        }
        if (std.math.isFinite(v.upper)) {
            const f = try rp.floorInt(try R.fromF64(v.upper));
            if (rationalLess(f, hi)) hi = f;
        }
        if (rationalLess(hi, lo)) return error.InfeasibleBounds;
        const is_01 = lo.num == 0 and lo.den == 1 and hi.num == 1 and hi.den == 1;
        return .{ .has_lo = true, .has_hi = true, .lo = lo, .hi = hi, .is_zero_one = is_01, .is_integer = true };
    }
    if (std.math.isFinite(v.lower)) {
        const q = try R.fromF64(v.lower);
        lo = if (is_integer) try rp.ceilInt(q) else q;
        has_lo = true;
    }
    if (std.math.isFinite(v.upper)) {
        const q = try R.fromF64(v.upper);
        hi = if (is_integer) try rp.floorInt(q) else q;
        has_hi = true;
    }
    if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
    const is_01 = include_zero_one_integers and is_integer and has_lo and has_hi and lo.num == 0 and lo.den == 1 and hi.num == 1 and hi.den == 1;
    return .{ .has_lo = has_lo, .has_hi = has_hi, .lo = lo, .hi = hi, .is_zero_one = is_01, .is_integer = is_integer };
}

fn exactF64FromInt(v: i128) !f64 {
    const q = R{ .num = v, .den = 1 };
    const f = try q.toF64Exact();
    const rt = try R.fromF64(f);
    if (!try rt.eql(q)) return error.InexactConversion;
    return if (f == 0) 0 else f;
}

fn canonicalRowRhs(row: model.Row, sign: RowSign) !R {
    const raw = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw)) return error.InfiniteRowBound;
    const q = try R.fromF64(raw);
    return if (sign == .lower) try q.neg() else q;
}

/// Computes exact coalesced `a_target`, `a_binary`, and `L_rest` over all `i not in {binary_var, target_var}`
/// on canonical `<=` row `(row, sign)`.
fn extractRowComponents(
    row: model.Row,
    sign: RowSign,
    binary_var: usize,
    target_var: usize,
    eb: []const EffectiveVarBounds,
) !struct { a_target: R, a_binary: R, l_rest: R } {
    var a_target = R.zero;
    var a_binary = R.zero;
    var l_rest = R.zero;
    for (row.terms) |t| {
        if (t.coefficient == 0) continue;
        var cf = try R.fromF64(t.coefficient);
        if (sign == .lower) cf = try cf.neg();
        if (t.variable == target_var) {
            a_target = try a_target.add(cf);
            continue;
        }
        if (t.variable == binary_var) {
            a_binary = try a_binary.add(cf);
            continue;
        }
        const b = eb[t.variable];
        if (cf.num > 0) {
            if (!b.has_lo) return error.UnboundedActivity;
            l_rest = try l_rest.add(try cf.mul(b.lo));
        } else if (cf.num < 0) {
            if (!b.has_hi) return error.UnboundedActivity;
            l_rest = try l_rest.add(try cf.mul(b.hi));
        }
    }
    return .{ .a_target = a_target, .a_binary = a_binary, .l_rest = l_rest };
}

/// Self-contained certificate proving a binary-conditional variable bound:
/// - `BoundDir.upper`: `x_target <= bound_at_zero + (bound_at_one - bound_at_zero) * x_binary`
/// - `BoundDir.lower`: `x_target >= bound_at_zero + (bound_at_one - bound_at_zero) * x_binary`
/// stored as primitive `i128` integers `(int_target_coeff, int_binary_coeff, int_rhs)` (`gcd == 1`)
/// and lossless binary64 canonical `<=` row `(terms, rhs)`.
pub const ImpliedBoundProof = struct {
    allocator: Allocator,
    source: model.Model,
    source_row: usize,
    sign: RowSign,
    binary_var: usize,
    target_var: usize,
    dir: BoundDir,
    row_rest_lower_activity: R,
    bound_at_zero: R,
    bound_at_one: R,
    scale: R,
    int_target_coeff: i128,
    int_binary_coeff: i128,
    int_rhs: i128,
    terms: []model.Term,
    rhs: f64,

    pub fn deinit(p: *ImpliedBoundProof) void {
        p.source.deinit();
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const ImpliedBoundProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently re-verifies every algebraic step directly against live `m`:
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. `binary_var != target_var`, `binary_var` is an unfixed 0-1 variable in `m`;
    /// 3. Exact `L_rest`, `a_target`, `a_binary`, `beta` on `(source_row, sign)` match and
    ///    derive exact `bound_at_zero` and `bound_at_one` (inward `floorInt`/`ceilInt` for
    ///    integers/binaries, clamped by `target_var`'s global bound when tighter);
    /// 4. `scale > 0` maps the canonical `<=` inequality to primitive `i128` integers
    ///    (`gcd == 1`) with lossless binary64 `terms` & `rhs` (zero dropped terms) and
    ///    exact canonical lower-bound shift when all lower bounds are finite.
    pub fn verify(p: *const ImpliedBoundProof, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        if (n < 2 or p.source_row >= m.constraints.items.len) return false;
        if (p.binary_var >= n or p.target_var >= n or p.binary_var == p.target_var) return false;
        if (!p.row_rest_lower_activity.valid() or !p.bound_at_zero.valid() or !p.bound_at_one.valid() or !p.scale.valid()) return false;
        if (p.scale.num <= 0) return false;

        var eb_stack: [64]EffectiveVarBounds = undefined;
        var eb_heap: ?[]EffectiveVarBounds = null;
        defer if (eb_heap) |eh| p.allocator.free(eh);
        const eb: []EffectiveVarBounds = if (n <= eb_stack.len) eb_stack[0..n] else blk: {
            const s = try p.allocator.alloc(EffectiveVarBounds, n);
            eb_heap = s;
            break :blk s;
        };
        for (m.variables.items, 0..) |mv, j| {
            eb[j] = effectiveBoundsForVar(mv, true) catch return false;
        }
        if (!eb[p.binary_var].is_zero_one) return false;

        const row = m.constraints.items[p.source_row];
        const beta = canonicalRowRhs(row, p.sign) catch return false;
        const comp = extractRowComponents(row, p.sign, p.binary_var, p.target_var, eb) catch return false;
        if (comp.a_target.num == 0 or comp.a_binary.num == 0) return false;
        if (!try comp.l_rest.eql(p.row_rest_lower_activity)) return false;

        const expected_dir: BoundDir = if (comp.a_target.num > 0) .upper else .lower;
        if (p.dir != expected_dir) return false;

        const rem0 = beta.sub(comp.l_rest) catch return false;
        const rem1 = rem0.sub(comp.a_binary) catch return false;
        var b0 = rem0.div(comp.a_target) catch return false;
        var b1 = rem1.div(comp.a_target) catch return false;

        const tb = eb[p.target_var];
        if (expected_dir == .upper) {
            if (tb.is_integer) {
                b0 = rp.floorInt(b0) catch return false;
                b1 = rp.floorInt(b1) catch return false;
            }
            if (tb.has_hi) {
                if (rationalGreater(b0, tb.hi)) b0 = tb.hi;
                if (rationalGreater(b1, tb.hi)) b1 = tb.hi;
            }
        } else {
            if (tb.is_integer) {
                b0 = rp.ceilInt(b0) catch return false;
                b1 = rp.ceilInt(b1) catch return false;
            }
            if (tb.has_lo) {
                if (rationalLess(b0, tb.lo)) b0 = tb.lo;
                if (rationalLess(b1, tb.lo)) b1 = tb.lo;
            }
        }

        if (!try b0.eql(p.bound_at_zero) or !try b1.eql(p.bound_at_one)) return false;
        if (try b0.eql(b1)) return false; // Must depend strictly on `x_binary`.

        // Canonical `<=` form: `q_k * x_k + q_j * x_j <= q_rhs`.
        const q_k: R = if (expected_dir == .upper) R.one else R{ .num = -1, .den = 1 };
        const q_j: R = if (expected_dir == .upper)
            (b0.sub(b1) catch return false)
        else
            (b1.sub(b0) catch return false);
        const q_rhs: R = if (expected_dir == .upper) b0 else (b0.neg() catch return false);

        const s_k = p.scale.mul(q_k) catch return false;
        const s_j = p.scale.mul(q_j) catch return false;
        const s_r = p.scale.mul(q_rhs) catch return false;
        if (s_k.den != 1 or s_j.den != 1 or s_r.den != 1) return false;
        if (s_k.num != p.int_target_coeff or s_j.num != p.int_binary_coeff or s_r.num != p.int_rhs) return false;
        if (p.int_target_coeff == 0 or p.int_binary_coeff == 0) return false;

        const mk = magnitude(p.int_target_coeff) catch return false;
        const mj = magnitude(p.int_binary_coeff) catch return false;
        const mr = magnitude(p.int_rhs) catch return false;
        if (gcdU128(gcdU128(mk, mj), mr) != 1) return false;

        const fk = exactF64FromInt(p.int_target_coeff) catch return false;
        const fj = exactF64FromInt(p.int_binary_coeff) catch return false;
        const fr = exactF64FromInt(p.int_rhs) catch return false;
        if (p.rhs != fr) return false;

        if (p.terms.len != 2) return false;
        if (p.target_var < p.binary_var) {
            if (p.terms[0].variable != p.target_var or p.terms[0].coefficient != fk) return false;
            if (p.terms[1].variable != p.binary_var or p.terms[1].coefficient != fj) return false;
        } else {
            if (p.terms[0].variable != p.binary_var or p.terms[0].coefficient != fj) return false;
            if (p.terms[1].variable != p.target_var or p.terms[1].coefficient != fk) return false;
        }

        // Canonical lower-bound shift exactness when all model lower bounds are finite.
        var all_finite_lo = true;
        for (m.variables.items) |mv| {
            if (!std.math.isFinite(mv.lower)) {
                all_finite_lo = false;
                break;
            }
        }
        if (all_finite_lo) {
            var shift = cert.Sum{};
            shift.add(p.rhs, 1);
            for (p.terms) |t| shift.add(-t.coefficient, m.variables.items[t.variable].lower);
            if (!shift.valid or shift.value() == null) return false;
        }
        return true;
    }
};

fn deriveRelationFromSnapshot(
    g: Allocator,
    source: *const model.Model,
    eb: []const EffectiveVarBounds,
    row_idx: usize,
    sign: RowSign,
    binary_var: usize,
    target_var: usize,
    options: Options,
    stats: ?*Stats,
) !ImpliedBoundProof {
    const n = source.variables.items.len;
    if (n < 2 or row_idx >= source.constraints.items.len or binary_var >= n or target_var >= n or binary_var == target_var) {
        return error.DimensionMismatch;
    }
    if (!eb[binary_var].is_zero_one) return error.NoImpliedBound;

    const row = source.constraints.items[row_idx];
    const beta = canonicalRowRhs(row, sign) catch |err| {
        if (stats) |s| {
            if (err == error.Overflow) s.skipped_domain += 1;
        }
        return err;
    };
    const comp = extractRowComponents(row, sign, binary_var, target_var, eb) catch |err| {
        if (stats) |s| {
            if (err == error.UnboundedActivity) s.skipped_unbounded += 1 else s.skipped_domain += 1;
        }
        return err;
    };
    if (comp.a_target.num == 0 or comp.a_binary.num == 0) return error.NoImpliedBound;

    const dir: BoundDir = if (comp.a_target.num > 0) .upper else .lower;
    const rem0 = try beta.sub(comp.l_rest);
    const rem1 = try rem0.sub(comp.a_binary);
    var b0 = try rem0.div(comp.a_target);
    var b1 = try rem1.div(comp.a_target);

    const tb = eb[target_var];
    var tightens_any = false;
    if (dir == .upper) {
        if (tb.is_integer) {
            b0 = try rp.floorInt(b0);
            b1 = try rp.floorInt(b1);
        }
        if (tb.has_hi) {
            if (rationalGreater(b0, tb.hi)) b0 = tb.hi;
            if (rationalGreater(b1, tb.hi)) b1 = tb.hi;
            tightens_any = rationalLess(b0, tb.hi) or rationalLess(b1, tb.hi);
        } else {
            tightens_any = true;
        }
    } else {
        if (tb.is_integer) {
            b0 = try rp.ceilInt(b0);
            b1 = try rp.ceilInt(b1);
        }
        if (tb.has_lo) {
            if (rationalLess(b0, tb.lo)) b0 = tb.lo;
            if (rationalLess(b1, tb.lo)) b1 = tb.lo;
            tightens_any = rationalGreater(b0, tb.lo) or rationalGreater(b1, tb.lo);
        } else {
            tightens_any = true;
        }
    }

    if (!tightens_any or try b0.eql(b1)) return error.NoImpliedBound;

    noteRational(stats, b0);
    noteRational(stats, b1);

    const q_k: R = if (dir == .upper) R.one else R{ .num = -1, .den = 1 };
    const q_j: R = if (dir == .upper) try b0.sub(b1) else try b1.sub(b0);
    const q_rhs: R = if (dir == .upper) b0 else try b0.neg();

    // Clear denominators via LCM and divide by GCD to primitive `i128` integers (`gcd == 1`).
    const d_kj = try lcmU128(@intCast(q_k.den), @intCast(q_j.den));
    const lcm_d = try lcmU128(d_kj, @intCast(q_rhs.den));
    const lcm_i128 = try u128ToI128(lcm_d);
    const lcm_q = R{ .num = lcm_i128, .den = 1 };

    const scaled_k = try q_k.mul(lcm_q);
    const scaled_j = try q_j.mul(lcm_q);
    const scaled_r = try q_rhs.mul(lcm_q);
    if (scaled_k.den != 1 or scaled_j.den != 1 or scaled_r.den != 1) return error.Overflow;

    const g_all = gcdU128(gcdU128(try magnitude(scaled_k.num), try magnitude(scaled_j.num)), try magnitude(scaled_r.num));
    if (g_all == 0) return error.NoImpliedBound;
    const g_i128 = try u128ToI128(g_all);

    const int_k = @divExact(scaled_k.num, g_i128);
    const int_j = @divExact(scaled_j.num, g_i128);
    const int_r = @divExact(scaled_r.num, g_i128);
    const scale = try R.init(lcm_i128, g_i128);

    if (options.max_coeff_mag) |cap| {
        if ((try magnitude(int_k)) > cap or (try magnitude(int_j)) > cap or (try magnitude(int_r)) > cap) {
            if (stats) |s| s.skipped_float += 1;
            return error.InexactConversion;
        }
    }

    const fk = exactF64FromInt(int_k) catch |err| {
        if (stats) |s| s.skipped_float += 1;
        return err;
    };
    const fj = exactF64FromInt(int_j) catch |err| {
        if (stats) |s| s.skipped_float += 1;
        return err;
    };
    const fr = exactF64FromInt(int_r) catch |err| {
        if (stats) |s| s.skipped_float += 1;
        return err;
    };

    const terms = try g.alloc(model.Term, 2);
    var terms_owned = true;
    errdefer if (terms_owned) g.free(terms);
    if (target_var < binary_var) {
        terms[0] = .{ .variable = target_var, .coefficient = fk };
        terms[1] = .{ .variable = binary_var, .coefficient = fj };
    } else {
        terms[0] = .{ .variable = binary_var, .coefficient = fj };
        terms[1] = .{ .variable = target_var, .coefficient = fk };
    }

    var src_clone = try source.clone(g);
    var src_clone_owned = true;
    errdefer if (src_clone_owned) src_clone.deinit();

    var proof = ImpliedBoundProof{
        .allocator = g,
        .source = src_clone,
        .source_row = row_idx,
        .sign = sign,
        .binary_var = binary_var,
        .target_var = target_var,
        .dir = dir,
        .row_rest_lower_activity = comp.l_rest,
        .bound_at_zero = b0,
        .bound_at_one = b1,
        .scale = scale,
        .int_target_coeff = int_k,
        .int_binary_coeff = int_j,
        .int_rhs = int_r,
        .terms = terms,
        .rhs = fr,
    };
    src_clone_owned = false;
    terms_owned = false;
    errdefer proof.deinit();

    const v_start = stamp(options);
    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidImpliedBoundProof;
    return proof;
}

/// Derive and verify an `ImpliedBoundProof` for `(binary_var, target_var)` on `(row_idx, sign)` of `m`.
/// Clones `m` before any `Clock.now` callback and fails closed with `error.SourceMutated`.
pub fn deriveRelation(
    g: Allocator,
    m: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    binary_var: usize,
    target_var: usize,
    options: Options,
    stats: ?*Stats,
) !ImpliedBoundProof {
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
    validateLinearModel(&snapshot) catch |err| {
        if (stats) |s| {
            s.build_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };

    const n = snapshot.variables.items.len;
    const eb = try g.alloc(EffectiveVarBounds, n);
    defer g.free(eb);
    for (snapshot.variables.items, 0..) |mv, j| {
        eb[j] = effectiveBoundsForVar(mv, options.include_zero_one_integers) catch |err| {
            if (stats) |s| s.build_ns +|= elapsed(options, start);
            return err;
        };
    }

    var proof = deriveRelationFromSnapshot(g, &snapshot, eb, row_idx, sign, binary_var, target_var, options, stats) catch |err| {
        if (stats) |s| s.build_ns +|= elapsed(options, start);
        return err;
    };
    errdefer proof.deinit();
    if (stats) |s| s.build_ns +|= elapsed(options, start);

    if (GuardedClock.upstreamMutated(options.clock) or !proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    if (stats) |s| {
        s.relations_derived += 1;
        if (proof.dir == .upper) s.upper_relations += 1 else s.lower_relations += 1;
    }
    return proof;
}

/// Verified collection of exact binary-conditional implied bounds on a linear `Model`.
pub const ImpliedBoundTable = struct {
    allocator: Allocator,
    source: model.Model,
    proofs: []ImpliedBoundProof,

    pub fn deinit(tbl: *ImpliedBoundTable) void {
        for (tbl.proofs) |*p| p.deinit();
        tbl.allocator.free(tbl.proofs);
        tbl.source.deinit();
        tbl.* = undefined;
    }

    pub fn matches(tbl: *const ImpliedBoundTable, m: *const model.Model) bool {
        return sameModel(&tbl.source, m);
    }

    pub fn verify(tbl: *const ImpliedBoundTable, m: *const model.Model) !bool {
        if (!tbl.matches(m)) return false;
        validateLinearModel(m) catch return false;
        for (tbl.proofs) |*p| {
            if (!try p.verify(m)) return false;
        }
        return true;
    }
};

fn isIgnorableRelationErr(err: anyerror) bool {
    return err == error.NoImpliedBound or
        err == error.UnboundedActivity or
        err == error.InfiniteRowBound or
        err == error.Overflow or
        err == error.InexactConversion or
        err == error.InvalidImpliedBoundProof;
}

/// Checks if relation `a` dominates `b` on the exact same `(binary_var, target_var, dir)`.
fn relationDominates(a: *const ImpliedBoundProof, b: *const ImpliedBoundProof) bool {
    if (a.binary_var != b.binary_var or a.target_var != b.target_var or a.dir != b.dir) return false;
    return if (a.dir == .upper)
        (!rationalGreater(a.bound_at_zero, b.bound_at_zero) and !rationalGreater(a.bound_at_one, b.bound_at_one))
    else
        (!rationalLess(a.bound_at_zero, b.bound_at_zero) and !rationalLess(a.bound_at_one, b.bound_at_one));
}

/// Build and independently verify an `ImpliedBoundTable` over all finite rows of `m`.
/// Clones `m` before any `Clock.now` callback and fails closed with `error.SourceMutated`.
pub fn buildTable(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !ImpliedBoundTable {
    @setFloatMode(.strict);
    if (stats) |s| s.table_builds += 1;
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
            s.build_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };

    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        const proofs = try g.alloc(ImpliedBoundProof, 0);
        source_owned = false;
        if (stats) |s| s.stopped_budget += 1;
        return .{ .allocator = g, .source = source, .proofs = proofs };
    }
    const n = source.variables.items.len;
    const eb = try g.alloc(EffectiveVarBounds, n);
    defer g.free(eb);
    for (source.variables.items, 0..) |mv, j| {
        eb[j] = effectiveBoundsForVar(mv, options.include_zero_one_integers) catch |err| {
            if (stats) |s| {
                s.build_ns +|= elapsed(options, start);
                if (err == error.InfeasibleBounds) s.skipped_domain += 1 else s.rejected_source += 1;
            }
            return err;
        };
    }

    var proofs: std.ArrayList(ImpliedBoundProof) = .empty;
    defer {
        for (proofs.items) |*p| p.deinit();
        proofs.deinit(g);
    }

    var active_vars: std.ArrayList(usize) = .empty;
    defer active_vars.deinit(g);

    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
    } else for (source.constraints.items, 0..) |row, r_idx| {
        if (options.max_relations > 0 and proofs.items.len >= options.max_relations) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (stats) |s| s.rows_scanned += 1;
        if (row.terms.len < 2) continue;

        active_vars.clearRetainingCapacity();
        for (row.terms) |t| {
            if (t.coefficient == 0) continue;
            var dup = false;
            for (active_vars.items) |prev| {
                if (prev == t.variable) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try active_vars.append(g, t.variable);
        }
        if (active_vars.items.len < 2) continue;
        std.sort.pdq(usize, active_vars.items, {}, std.sort.asc(usize));

        // Skip rows with no unfixed 0-1 variable.
        var has_bin = false;
        for (active_vars.items) |v| {
            if (eb[v].is_zero_one) {
                has_bin = true;
                break;
            }
        }
        if (!has_bin) continue;

        for ([_]RowSign{ .upper, .lower }) |sgn| {
            if (options.max_relations > 0 and proofs.items.len >= options.max_relations) break;
            const raw_bnd = if (sgn == .upper) row.upper else row.lower;
            if (!std.math.isFinite(raw_bnd)) continue;

            // Quick unboundedness check: if >= 2 variables lack their required lower-activity bound,
            // no pair `(b, k)` with `b` already bounded (`0-1`) can yield a finite `L_rest`!
            var missing_lo_cnt: usize = 0;
            for (active_vars.items) |v| {
                const cf = rowCoeffOfSimple(row, sgn, v) catch {
                    missing_lo_cnt = 99;
                    break;
                };
                if (cf.num > 0 and !eb[v].has_lo) missing_lo_cnt += 1;
                if (cf.num < 0 and !eb[v].has_hi) missing_lo_cnt += 1;
                if (missing_lo_cnt >= 2) break;
            }
            if (missing_lo_cnt >= 2) {
                if (stats) |s| s.skipped_unbounded += 1;
                continue;
            }

            for (active_vars.items) |b_var| {
                if (!eb[b_var].is_zero_one) continue;
                for (active_vars.items) |t_var| {
                    if (t_var == b_var) continue;
                    if (options.max_relations > 0 and proofs.items.len >= options.max_relations) break;
                    if (budgetExceeded(options, start)) break;

                    var p = deriveRelationFromSnapshot(g, &source, eb, r_idx, sgn, b_var, t_var, options, stats) catch |err| {
                        if (isIgnorableRelationErr(err)) continue;
                        if (stats) |s| s.build_ns +|= elapsed(options, start);
                        return err;
                    };
                    var p_owned = true;
                    errdefer if (p_owned) p.deinit();

                    // Check domination against already-collected relations for `(b_var, t_var, dir)`.
                    var dominated = false;
                    var replace_idx: ?usize = null;
                    for (proofs.items, 0..) |*prev, idx| {
                        if (relationDominates(prev, &p)) {
                            dominated = true;
                            break;
                        }
                        if (relationDominates(&p, prev)) {
                            replace_idx = idx;
                            break;
                        }
                    }
                    if (dominated) {
                        p.deinit();
                        p_owned = false;
                        continue;
                    }
                    if (replace_idx) |ri| {
                        proofs.items[ri].deinit();
                        proofs.items[ri] = p;
                        p_owned = false;
                    } else {
                        try proofs.append(g, p);
                        p_owned = false;
                    }
                }
            }
        }
    }

    if (stats) |s| s.build_ns +|= elapsed(options, start);

    const proofs_owned = try proofs.toOwnedSlice(g);
    var proofs_owned_flag = true;
    errdefer if (proofs_owned_flag) {
        for (proofs_owned) |*p| p.deinit();
        g.free(proofs_owned);
    };

    var tbl = ImpliedBoundTable{
        .allocator = g,
        .source = source,
        .proofs = proofs_owned,
    };
    source_owned = false;
    proofs_owned_flag = false;
    errdefer tbl.deinit();

    const v_start = stamp(options);
    const ok = tbl.verify(&tbl.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidImpliedBoundProof;

    if (GuardedClock.upstreamMutated(options.clock) or !tbl.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (stats) |s| {
        s.relations_derived += tbl.proofs.len;
        for (tbl.proofs) |*p| {
            if (p.dir == .upper) s.upper_relations += 1 else s.lower_relations += 1;
        }
    }
    return tbl;
}

fn rowCoeffOfSimple(row: model.Row, sign: RowSign, variable: usize) !R {
    var acc = R.zero;
    for (row.terms) |t| {
        if (t.variable != variable or t.coefficient == 0) continue;
        var cf = try R.fromF64(t.coefficient);
        if (sign == .lower) cf = try cf.neg();
        acc = try acc.add(cf);
    }
    return acc;
}

fn rowTermsEqual(a: []const model.Term, b: []const model.Term) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
    }
    return true;
}

fn exactViolation(terms: []const model.Term, rhs: f64, x_lp: []const f64, min_viol: f64) bool {
    var diff = cert.Sum{};
    for (terms) |t| diff.add(t.coefficient, x_lp[t.variable]);
    diff.add(-rhs, 1);
    diff.add(-min_viol, 1);
    return diff.valid and !diff.negative and !diff.zero();
}

/// Separate violated verified implied-bound / VUB / VLB cuts using prebuilt `tbl` and optimal `lp`,
/// atomically committing verified cuts into `m.constraints`.
/// Validates finite `lp.x` (`error.InvalidSourceLp`) and rejects `Clock.now` mutations (`error.SourceMutated`).
pub fn separateWithTable(
    m: *model.Model,
    tbl: *const ImpliedBoundTable,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: ?*Stats,
) !usize {
    @setFloatMode(.strict);
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return 0;
    }
    const g = m.allocator;

    var snapshot = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer snapshot.deinit();

    const x_lp_snap = g.dupe(f64, lp.x) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer g.free(x_lp_snap);

    const lp_status_snap = lp.status;
    const lp_source_matched_pre = sameModel(&snapshot, &lp.source);
    const tbl_compatible_pre = isNodeRestrictionOf(&tbl.source, &snapshot);

    const start = stamp(options);
    validateLinearModel(&snapshot) catch |err| {
        if (stats) |s| {
            s.separate_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };

    const n = snapshot.variables.items.len;
    var lp_x_finite = true;
    for (x_lp_snap) |v| {
        if (!std.math.isFinite(v)) {
            lp_x_finite = false;
            break;
        }
    }
    if (lp_status_snap != .optimal or x_lp_snap.len != n or !lp_source_matched_pre or !lp_x_finite or !tbl_compatible_pre) {
        if (stats) |s| {
            s.separate_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidSourceLp;
    }

    if (limit == 0 or tbl.proofs.len == 0) {
        if (stats) |s| s.separate_ns +|= elapsed(options, start);
        if (!sameModel(&snapshot, m) or !sameModel(&snapshot, &lp.source) or lp.status != lp_status_snap or !sameF64Slice(x_lp_snap, lp.x)) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return 0;
    }

    const Cand = struct { idx: usize, norm_viol: f64 };
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(g);

    for (tbl.proofs, 0..) |*p, idx| {
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (stats) |s| s.attempted += 1;
        if (!exactViolation(p.terms, p.rhs, x_lp_snap, options.min_violation)) continue;

        // Compute deterministic Euclidean-normalized violation for cut ranking.
        var lhs: f64 = 0;
        var norm2: f64 = 0;
        for (p.terms) |t| {
            lhs += t.coefficient * x_lp_snap[t.variable];
            norm2 += t.coefficient * t.coefficient;
        }
        const nv = if (norm2 > 0) (lhs - p.rhs) / @sqrt(norm2) else 0;
        if (std.math.isFinite(nv) and nv > 0) {
            try cands.append(g, .{ .idx = idx, .norm_viol = nv });
        }
    }

    std.sort.pdq(Cand, cands.items, {}, struct {
        fn less(_: void, a: Cand, b: Cand) bool {
            if (a.norm_viol != b.norm_viol) return a.norm_viol > b.norm_viol;
            return a.idx < b.idx;
        }
    }.less);

    var staged_rows: std.ArrayList(model.Row) = .empty;
    defer {
        for (staged_rows.items) |r| g.free(r.terms);
        staged_rows.deinit(g);
    }

    for (cands.items) |c| {
        if (staged_rows.items.len >= limit) break;
        const p = &tbl.proofs[c.idx];

        // Deduplicate against existing model constraints and already staged cuts.
        var dup = false;
        for (snapshot.constraints.items) |prev| {
            if (!std.math.isFinite(prev.lower) and prev.upper == p.rhs and rowTermsEqual(prev.terms, p.terms)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            for (staged_rows.items) |prev| {
                if (prev.upper == p.rhs and rowTermsEqual(prev.terms, p.terms)) {
                    dup = true;
                    break;
                }
            }
        }
        if (dup) continue;

        const terms_copy = try g.dupe(model.Term, p.terms);
        var terms_owned = true;
        errdefer if (terms_owned) g.free(terms_copy);
        try staged_rows.append(g, .{
            .terms = terms_copy,
            .lower = -model.inf,
            .upper = p.rhs,
        });
        terms_owned = false;
    }

    if (stats) |s| s.separate_ns +|= elapsed(options, start);

    // Pre-reserve capacity BEFORE final source-match check so commit is OOM-atomic!
    try m.constraints.ensureUnusedCapacity(g, staged_rows.items.len);
    if (GuardedClock.upstreamMutated(options.clock) or
        !sameModel(&snapshot, m) or
        !sameModel(&snapshot, &lp.source) or
        lp.status != lp_status_snap or
        !sameF64Slice(x_lp_snap, lp.x))
    {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return 0;
    }
    const added = staged_rows.items.len;
    m.constraints.appendSliceAssumeCapacity(staged_rows.items);
    staged_rows.clearRetainingCapacity();
    if (stats) |s| s.admitted += added;
    return added;
}

/// Convenience one-shot implied-bound cut separator: builds a verified `ImpliedBoundTable` on `m`
/// and runs `separateWithTable`.
pub fn separate(
    m: *model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: ?*Stats,
) !usize {
    const g = m.allocator;
    var tbl = try buildTable(g, m, options, stats);
    defer tbl.deinit();
    return separateWithTable(m, &tbl, lp, limit, options, stats);
}

fn boundToF64Safe(q: R, dir: BoundDir, is_integer: bool) ?f64 {
    if (is_integer) {
        return q.toF64Exact() catch null;
    }
    const enc = q.bounds() catch return null;
    const f = if (dir == .upper) enc.upper else enc.lower;
    return if (std.math.isFinite(f)) (if (f == 0) 0 else f) else null;
}

fn faceContradicts(q: R, dir: BoundDir, cur_lo: f64, cur_hi: f64) bool {
    if (dir == .upper) {
        if (!std.math.isFinite(cur_lo)) return false;
        const lo_q = R.fromF64(cur_lo) catch return false;
        return rationalLess(q, lo_q);
    } else {
        if (!std.math.isFinite(cur_hi)) return false;
        const hi_q = R.fromF64(cur_hi) catch return false;
        return rationalGreater(q, hi_q);
    }
}

/// Apply proven global bound tightenings and forced binary fixings deduced from `tbl`
/// directly to `m` (OOM-atomic, inward exact integers / outward continuous bounds).
pub fn applyGlobalBounds(
    tbl: *const ImpliedBoundTable,
    m: *model.Model,
    stats: ?*Stats,
) !PropagationStatus {
    if (!isNodeRestrictionOf(&tbl.source, m)) return error.SourceMutated;
    if (tbl.proofs.len == 0) return .unchanged;

    const g = m.allocator;
    const n = m.variables.items.len;
    const new_lo = try g.alloc(f64, n);
    defer g.free(new_lo);
    const new_hi = try g.alloc(f64, n);
    defer g.free(new_hi);
    for (m.variables.items, 0..) |v, j| {
        new_lo[j] = v.lower;
        new_hi[j] = v.upper;
        if (v.lower > v.upper) return .infeasible;
    }

    var bounds_tightened: usize = 0;
    var binaries_fixed: usize = 0;

    for (tbl.proofs) |*p| {
        const b = p.binary_var;
        const k = p.target_var;
        const k_int = m.variables.items[k].kind != .continuous;

        // Check if either face `x_b = 0` or `x_b = 1` contradicts `x_k`'s bounds!
        const zero_bad = faceContradicts(p.bound_at_zero, p.dir, new_lo[k], new_hi[k]);
        const one_bad = faceContradicts(p.bound_at_one, p.dir, new_lo[k], new_hi[k]);
        if (zero_bad and one_bad) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
        if (zero_bad) {
            if (1.0 < new_lo[b] or 1.0 > new_hi[b]) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
            if (new_lo[b] != 1.0 or new_hi[b] != 1.0) {
                new_lo[b] = 1.0;
                new_hi[b] = 1.0;
                binaries_fixed += 1;
            }
        } else if (one_bad) {
            if (0.0 < new_lo[b] or 0.0 > new_hi[b]) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
            if (new_lo[b] != 0.0 or new_hi[b] != 0.0) {
                new_lo[b] = 0.0;
                new_hi[b] = 0.0;
                binaries_fixed += 1;
            }
        }

        // Global bound across active faces of `x_b`:
        const can_zero = new_lo[b] <= 0.0 and 0.0 <= new_hi[b];
        const can_one = new_lo[b] <= 1.0 and 1.0 <= new_hi[b];
        if (!can_zero and !can_one) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
        const eff_q: R = if (can_zero and !can_one)
            p.bound_at_zero
        else if (!can_zero and can_one)
            p.bound_at_one
        else if (p.dir == .upper)
            (if (rationalGreater(p.bound_at_zero, p.bound_at_one)) p.bound_at_zero else p.bound_at_one)
        else
            (if (rationalLess(p.bound_at_zero, p.bound_at_one)) p.bound_at_zero else p.bound_at_one);

        if (faceContradicts(eff_q, p.dir, new_lo[k], new_hi[k])) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
        if (boundToF64Safe(eff_q, p.dir, k_int)) |f_bnd| {
            if (p.dir == .upper and f_bnd < new_hi[k]) {
                new_hi[k] = f_bnd;
                bounds_tightened += 1;
            } else if (p.dir == .lower and f_bnd > new_lo[k]) {
                new_lo[k] = f_bnd;
                bounds_tightened += 1;
            }
            if (new_lo[k] > new_hi[k]) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
        }
    }

    if (bounds_tightened == 0 and binaries_fixed == 0) return .unchanged;
    for (m.variables.items, new_lo, new_hi) |*v, lo, hi| {
        v.lower = lo;
        v.upper = hi;
    }
    if (stats) |s| {
        s.global_bounds_tightened += bounds_tightened;
        s.global_binaries_fixed += binaries_fixed;
    }
    return .tightened;
}

/// Exact node-local propagation of proven implied bounds on `node_model` (OOM-atomic).
/// Whenever a binary `x_j` is fixed to `0` or `1` (or an implied face contradicts `x_k`),
/// tightens `x_k` (outward for continuous, exact inward integer for integer/binary) or
/// fixes `x_j`, iterating to a deterministic fixpoint (max 4 passes).
pub fn propagateNode(
    tbl: *const ImpliedBoundTable,
    node_model: *model.Model,
    stats: ?*Stats,
) !PropagationStatus {
    if (!isNodeRestrictionOf(&tbl.source, node_model)) return error.SourceMutated;
    if (stats) |s| s.propagations += 1;
    if (tbl.proofs.len == 0) return .unchanged;

    const g = node_model.allocator;
    const n = node_model.variables.items.len;
    const new_lo = try g.alloc(f64, n);
    defer g.free(new_lo);
    const new_hi = try g.alloc(f64, n);
    defer g.free(new_hi);
    for (node_model.variables.items, 0..) |v, j| {
        new_lo[j] = v.lower;
        new_hi[j] = v.upper;
        if (v.lower > v.upper) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
    }

    var total_updates: usize = 0;
    for (0..4) |_| {
        var changed = false;
        for (tbl.proofs) |*p| {
            const b = p.binary_var;
            const k = p.target_var;
            const k_int = node_model.variables.items[k].kind != .continuous;

            // Reverse implication: check if either face contradicts `x_k`.
            const zero_bad = faceContradicts(p.bound_at_zero, p.dir, new_lo[k], new_hi[k]);
            const one_bad = faceContradicts(p.bound_at_one, p.dir, new_lo[k], new_hi[k]);
            if (zero_bad and one_bad) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
            if (zero_bad) {
                if (1.0 < new_lo[b] or 1.0 > new_hi[b]) {
                    if (stats) |s| s.propagated_cutoffs += 1;
                    return .infeasible;
                }
                if (new_lo[b] != 1.0 or new_hi[b] != 1.0) {
                    new_lo[b] = 1.0;
                    new_hi[b] = 1.0;
                    total_updates += 1;
                    changed = true;
                }
            } else if (one_bad) {
                if (0.0 < new_lo[b] or 0.0 > new_hi[b]) {
                    if (stats) |s| s.propagated_cutoffs += 1;
                    return .infeasible;
                }
                if (new_lo[b] != 0.0 or new_hi[b] != 0.0) {
                    new_lo[b] = 0.0;
                    new_hi[b] = 0.0;
                    total_updates += 1;
                    changed = true;
                }
            }

            // Forward implication: when `x_b` is fixed to `0` or `1`, apply exact face bound to `x_k`.
            const fixed_zero = new_lo[b] == 0.0 and new_hi[b] == 0.0;
            const fixed_one = new_lo[b] == 1.0 and new_hi[b] == 1.0;
            if (!fixed_zero and !fixed_one) continue;
            const face_q = if (fixed_zero) p.bound_at_zero else p.bound_at_one;
            if (faceContradicts(face_q, p.dir, new_lo[k], new_hi[k])) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
            if (boundToF64Safe(face_q, p.dir, k_int)) |f_bnd| {
                if (p.dir == .upper and f_bnd < new_hi[k]) {
                    new_hi[k] = f_bnd;
                    total_updates += 1;
                    changed = true;
                } else if (p.dir == .lower and f_bnd > new_lo[k]) {
                    new_lo[k] = f_bnd;
                    total_updates += 1;
                    changed = true;
                }
                if (new_lo[k] > new_hi[k]) {
                    if (stats) |s| s.propagated_cutoffs += 1;
                    return .infeasible;
                }
            }
        }
        if (!changed) break;
    }

    if (total_updates == 0) return .unchanged;
    for (node_model.variables.items, new_lo, new_hi) |*v, lo, hi| {
        v.lower = lo;
        v.upper = hi;
    }
    if (stats) |s| s.propagated_bounds += total_updates;
    return .tightened;
}
