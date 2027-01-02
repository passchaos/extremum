//! Checked exact-rational 0-1 conflict graph, clique cuts & node implication propagation (`extremum.exact_conflict`).
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Deduces pairwise binary conflicts `val(a, x) + val(b, x) <= 1` over literals
//!   `l in {x_j, 1 - x_j}` on eligible 0-1 variables strictly from checked exact
//!   row lower activities (`origin = .row`) and bounded exact FBBT probing chains
//!   (`origin = .probe`), failing closed cleanly on unbounded activities or `i128`
//!   overflow.
//! - Every edge is backed by an independently replayable `ConflictEdgeProof`
//!   (`verify(allocator, m)` re-checks the exact row/probe derivation against live `m`).
//! - Separates violated conflict-clique cuts `sum_{l in Q} val(l, x) <= 1` (`|Q| >= 3`)
//!   deterministically via greedy + bounded Bron-Kerbosch clique search, emitting
//!   self-contained `CliqueProof`s (`verify`, `matches`, `deinit`) with exact `+1/-1`
//!   binary64 coefficients and exact integer RHS `1 - #{negated literals}`.
//! - Propagates proven binary implications (`val(l, x) = 1 => val(nb, x) = 0`)
//!   inside B&B nodes with zero tolerance (`propagateNode`), tightening bounds and
//!   pruning infeasible subtrees deterministically (`1T == 4T`).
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
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const Literal = struct {
    variable: usize,
    /// `false` represents `x_j`; `true` represents `1 - x_j`.
    negated: bool = false,

    pub fn complement(l: Literal) Literal {
        return .{ .variable = l.variable, .negated = !l.negated };
    }

    pub fn eql(a: Literal, b: Literal) bool {
        return a.variable == b.variable and a.negated == b.negated;
    }

    pub fn less(a: Literal, b: Literal) bool {
        if (a.variable != b.variable) return a.variable < b.variable;
        return !a.negated and b.negated;
    }

    pub fn index(l: Literal) usize {
        return l.variable * 2 + @as(usize, @intFromBool(l.negated));
    }

    pub fn evalF64(l: Literal, x: []const f64) f64 {
        const v = x[l.variable];
        return if (l.negated) 1.0 - v else v;
    }
};

pub const EdgeOrigin = enum {
    /// Direct single-row lower-activity conflict: `L_row + weight_a + weight_b > row_rhs`.
    row,
    /// Bounded exact FBBT probing chain assuming `val(a) = 1` and `val(b) = 1` leads to contradiction.
    probe,
};

pub const ProbeStep = struct {
    row_idx: usize,
    sign: RowSign,
    variable: usize,
    is_lower: bool,
    bound: R,
};

pub const PropagationStatus = enum {
    unchanged,
    tightened,
    infeasible,
};

pub const Options = struct {
    /// Also include general `.integer` variables whose effective integer domain is `[0, 1]`.
    include_zero_one_integers: bool = true,
    /// Deduce additional pairwise conflicts via bounded exact FBBT probing (`origin = .probe`).
    probe_implications: bool = true,
    /// Maximum number of unfixed 0-1 variables to probe when `probe_implications = true`.
    max_probe_vars: usize = 64,
    /// Maximum FBBT implication chain length stored in a `.probe` edge proof.
    max_probe_steps: usize = 4,
    /// Maximum number of conflict edges stored in `ConflictGraph` (`0` = unlimited).
    max_edges: usize = 8192,
    /// Maximum clique cuts added per separation round.
    max_cuts_per_round: usize = 16,
    /// Maximum total clique cuts admitted across rounds by MILP driver.
    max_total_cuts: usize = 128,
    /// Maximum top fractional neighbor candidates explored in bounded Bron-Kerbosch search.
    max_bk_candidates: usize = 24,
    /// Maximum recursive Bron-Kerbosch nodes per seed literal.
    max_bk_nodes: usize = 512,
    /// Minimum LP literal value `val(l, x_lp)` considered for clique separation.
    min_literal_value: f64 = 1e-4,
    /// Minimum strict violation `sum_{l in Q} val(l, x_lp) - 1` required to emit a clique cut.
    min_violation: f64 = 1e-4,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    graph_builds: usize = 0,
    rows_scanned: usize = 0,
    row_edges: usize = 0,
    probe_edges: usize = 0,
    unary_fixings: usize = 0,
    rounds: usize = 0,
    attempted: usize = 0,
    admitted: usize = 0,
    propagations: usize = 0,
    propagated_fixings: usize = 0,
    propagated_cutoffs: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    max_clique_size: usize = 0,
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

/// Checks that `node` is a compatible bound/cut restriction of `base`:
/// identical variable count/costs/kinds/objective, tighter or equal variable bounds,
/// and all original `base` constraints still present at indices `0..base.constraints.len`.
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

/// Checks if variable `v` has a valid 0-1 domain (even if already fixed to 0 or 1, used for proof verification).
fn isZeroOneVariable(v: model.Variable) !bool {
    if (v.kind == .binary) return true;
    if (v.kind != .integer) return false;
    if (!std.math.isFinite(v.lower) or !std.math.isFinite(v.upper)) return false;
    const lo = try rp.ceilInt(try R.fromF64(v.lower));
    const hi = try rp.floorInt(try R.fromF64(v.upper));
    if (rationalLess(hi, lo)) return false;
    return !rationalLess(lo, R.zero) and !rationalGreater(hi, R.one);
}

fn canonicalRowBounds(row: model.Row, sign: RowSign) !R {
    const raw = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw)) return error.InfiniteRowBound;
    const q = try R.fromF64(raw);
    return if (sign == .lower) try q.neg() else q;
}

/// Computes exact finite minimum activity `L_row = min sum c_i x_i` over `eb`
/// on canonical `<=` row `(row, sign)`, accumulating duplicate terms exactly.
fn computeRowLowerActivity(row: model.Row, sign: RowSign, eb: []const EffectiveVarBounds) !R {
    var l_row = R.zero;
    for (row.terms) |t| {
        if (t.coefficient == 0) continue;
        var cf = try R.fromF64(t.coefficient);
        if (sign == .lower) cf = try cf.neg();
        const b = eb[t.variable];
        if (cf.num > 0) {
            if (!b.has_lo) return error.UnboundedActivity;
            l_row = try l_row.add(try cf.mul(b.lo));
        } else if (cf.num < 0) {
            if (!b.has_hi) return error.UnboundedActivity;
            l_row = try l_row.add(try cf.mul(b.hi));
        }
    }
    return l_row;
}

/// Extracts exact coalesced canonical `<=` coefficient of `variable` in `(row, sign)`.
fn rowCoeffOf(row: model.Row, sign: RowSign, variable: usize) !R {
    var acc = R.zero;
    for (row.terms) |t| {
        if (t.variable != variable or t.coefficient == 0) continue;
        var cf = try R.fromF64(t.coefficient);
        if (sign == .lower) cf = try cf.neg();
        acc = try acc.add(cf);
    }
    return acc;
}

/// Exact FBBT single-variable bound implied by canonical `<=` row `(row, sign)` under `eb`.
/// Returns `{ is_lower, bound }` for `target_var` (strictly inward for integer/binary vars),
/// or `error.UnboundedActivity` / `error.NoTightening` if row cannot bound `target_var`.
fn implyBoundFromRow(
    row: model.Row,
    sign: RowSign,
    target_var: usize,
    eb: []const EffectiveVarBounds,
) !struct { is_lower: bool, bound: R } {
    const beta = try canonicalRowBounds(row, sign);
    var coeff_t = R.zero;
    var l_other = R.zero;
    for (row.terms) |t| {
        if (t.coefficient == 0) continue;
        var cf = try R.fromF64(t.coefficient);
        if (sign == .lower) cf = try cf.neg();
        if (t.variable == target_var) {
            coeff_t = try coeff_t.add(cf);
            continue;
        }
        const b = eb[t.variable];
        if (cf.num > 0) {
            if (!b.has_lo) return error.UnboundedActivity;
            l_other = try l_other.add(try cf.mul(b.lo));
        } else if (cf.num < 0) {
            if (!b.has_hi) return error.UnboundedActivity;
            l_other = try l_other.add(try cf.mul(b.hi));
        }
    }
    if (coeff_t.num == 0) return error.NoTightening;
    const rem = try beta.sub(l_other);
    const raw = try rem.div(coeff_t);
    if (coeff_t.num > 0) {
        const bnd = if (eb[target_var].is_integer) try rp.floorInt(raw) else raw;
        return .{ .is_lower = false, .bound = bnd };
    } else {
        const bnd = if (eb[target_var].is_integer) try rp.ceilInt(raw) else raw;
        return .{ .is_lower = true, .bound = bnd };
    }
}

fn literalWeightForCoeff(cf: R, lit: Literal) ?R {
    if (cf.num > 0 and !lit.negated) return cf;
    if (cf.num < 0 and lit.negated) return cf.neg() catch null;
    return null;
}

/// Self-contained proof of a global unary 0-1 fixing `val(literal, x) = 0`.
pub const UnaryFixProof = struct {
    literal: Literal,
    row_idx: usize,
    sign: RowSign,
    row_lower_activity: R,
    row_rhs: R,
    weight: R,

    pub fn verify(u: *const UnaryFixProof, allocator: Allocator, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        validateLinearModel(m) catch return false;
        const n = m.variables.items.len;
        if (u.literal.variable >= n or u.row_idx >= m.constraints.items.len) return false;
        if (!u.row_lower_activity.valid() or !u.row_rhs.valid() or !u.weight.valid() or u.weight.num <= 0) return false;
        if (!(isZeroOneVariable(m.variables.items[u.literal.variable]) catch return false)) return false;

        var eb_stack: [64]EffectiveVarBounds = undefined;
        var eb_heap: ?[]EffectiveVarBounds = null;
        defer if (eb_heap) |eh| allocator.free(eh);
        const eb: []EffectiveVarBounds = if (n <= eb_stack.len) eb_stack[0..n] else blk: {
            const s = try allocator.alloc(EffectiveVarBounds, n);
            eb_heap = s;
            break :blk s;
        };
        for (m.variables.items, 0..) |mv, j| {
            eb[j] = effectiveBoundsForVar(mv, true) catch return false;
        }
        if (!eb[u.literal.variable].is_zero_one) return false;

        const row = m.constraints.items[u.row_idx];
        const rhs = canonicalRowBounds(row, u.sign) catch return false;
        if (!try rhs.eql(u.row_rhs)) return false;
        const l_row = computeRowLowerActivity(row, u.sign, eb) catch return false;
        if (!try l_row.eql(u.row_lower_activity)) return false;
        const cf = rowCoeffOf(row, u.sign, u.literal.variable) catch return false;
        const w = literalWeightForCoeff(cf, u.literal) orelse return false;
        if (!try w.eql(u.weight)) return false;

        const sum = l_row.add(w) catch return false;
        return rationalGreater(sum, rhs);
    }
};

/// Self-contained exact proof of pairwise binary conflict `val(a, x) + val(b, x) <= 1` (`a.variable < b.variable`).
pub const ConflictEdgeProof = struct {
    a: Literal,
    b: Literal,
    origin: EdgeOrigin,
    row_idx: usize,
    sign: RowSign,
    row_lower_activity: R,
    row_rhs: R,
    weight_a: R,
    weight_b: R,
    probe_steps: []ProbeStep = &.{},
    /// For `.probe`: `false` means assume `val(a) = 1` and derive contradiction with `val(b) = 1`;
    /// `true` means assume `val(b) = 1` and derive contradiction with `val(a) = 1`.
    probe_from_b: bool = false,

    pub fn deinit(e: *ConflictEdgeProof, allocator: Allocator) void {
        if (e.probe_steps.len > 0) allocator.free(e.probe_steps);
        e.* = undefined;
    }

    pub fn clone(e: *const ConflictEdgeProof, allocator: Allocator) !ConflictEdgeProof {
        const steps_copy: []ProbeStep = if (e.probe_steps.len > 0)
            try allocator.dupe(ProbeStep, e.probe_steps)
        else
            &.{};
        var out = e.*;
        out.probe_steps = steps_copy;
        return out;
    }

    pub fn verify(e: *const ConflictEdgeProof, allocator: Allocator, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        validateLinearModel(m) catch return false;
        const n = m.variables.items.len;
        if (e.a.variable >= n or e.b.variable >= n or e.a.variable >= e.b.variable) return false;
        if (!(isZeroOneVariable(m.variables.items[e.a.variable]) catch return false)) return false;
        if (!(isZeroOneVariable(m.variables.items[e.b.variable]) catch return false)) return false;

        var eb_stack: [64]EffectiveVarBounds = undefined;
        var eb_heap: ?[]EffectiveVarBounds = null;
        defer if (eb_heap) |eh| allocator.free(eh);
        const eb: []EffectiveVarBounds = if (n <= eb_stack.len) eb_stack[0..n] else blk: {
            const s = try allocator.alloc(EffectiveVarBounds, n);
            eb_heap = s;
            break :blk s;
        };
        for (m.variables.items, 0..) |mv, j| {
            eb[j] = effectiveBoundsForVar(mv, true) catch return false;
        }

        switch (e.origin) {
            .row => {
                if (e.probe_steps.len != 0 or e.probe_from_b) return false;
                if (e.row_idx >= m.constraints.items.len) return false;
                if (!e.row_lower_activity.valid() or !e.row_rhs.valid() or !e.weight_a.valid() or !e.weight_b.valid()) return false;
                if (e.weight_a.num <= 0 or e.weight_b.num <= 0) return false;
                if (!eb[e.a.variable].is_zero_one or !eb[e.b.variable].is_zero_one) return false;

                const row = m.constraints.items[e.row_idx];
                const rhs = canonicalRowBounds(row, e.sign) catch return false;
                if (!try rhs.eql(e.row_rhs)) return false;
                const l_row = computeRowLowerActivity(row, e.sign, eb) catch return false;
                if (!try l_row.eql(e.row_lower_activity)) return false;

                const cf_a = rowCoeffOf(row, e.sign, e.a.variable) catch return false;
                const cf_b = rowCoeffOf(row, e.sign, e.b.variable) catch return false;
                const wa = literalWeightForCoeff(cf_a, e.a) orelse return false;
                const wb = literalWeightForCoeff(cf_b, e.b) orelse return false;
                if (!try wa.eql(e.weight_a) or !try wb.eql(e.weight_b)) return false;

                const sum1 = l_row.add(wa) catch return false;
                const sum2 = sum1.add(wb) catch return false;
                return rationalGreater(sum2, rhs);
            },
            .probe => {
                if (e.probe_steps.len == 0) return false;
                if (!e.weight_a.valid() or !e.weight_b.valid() or e.weight_a.num != 0 or e.weight_b.num != 0) return false;

                const src_lit = if (e.probe_from_b) e.b else e.a;
                const tgt_lit = if (e.probe_from_b) e.a else e.b;
                const v_src: R = if (src_lit.negated) R.zero else R.one;
                const v_tgt: R = if (tgt_lit.negated) R.zero else R.one;

                // Assume `val(src_lit) = 1` on `eb`.
                if (eb[src_lit.variable].has_lo and rationalLess(v_src, eb[src_lit.variable].lo)) return false;
                if (eb[src_lit.variable].has_hi and rationalGreater(v_src, eb[src_lit.variable].hi)) return false;
                eb[src_lit.variable].lo = v_src;
                eb[src_lit.variable].hi = v_src;
                eb[src_lit.variable].has_lo = true;
                eb[src_lit.variable].has_hi = true;

                for (e.probe_steps) |st| {
                    if (st.row_idx >= m.constraints.items.len or st.variable >= n or !st.bound.valid()) return false;
                    const derived = implyBoundFromRow(m.constraints.items[st.row_idx], st.sign, st.variable, eb) catch return false;
                    if (derived.is_lower != st.is_lower) return false;
                    if (!try derived.bound.eql(st.bound)) return false;
                    if (st.is_lower) {
                        if (!eb[st.variable].has_lo or rationalGreater(st.bound, eb[st.variable].lo)) {
                            eb[st.variable].lo = st.bound;
                            eb[st.variable].has_lo = true;
                        }
                    } else {
                        if (!eb[st.variable].has_hi or rationalLess(st.bound, eb[st.variable].hi)) {
                            eb[st.variable].hi = st.bound;
                            eb[st.variable].has_hi = true;
                        }
                    }
                }

                // Proved `val(src_lit) = 1 => val(tgt_lit) = 1` lies strictly outside `eb[tgt_lit.variable]`.
                const tb = eb[tgt_lit.variable];
                if (tb.has_lo and rationalLess(v_tgt, tb.lo)) return true;
                if (tb.has_hi and rationalGreater(v_tgt, tb.hi)) return true;
                return false;
            },
        }
    }
};

fn edgeKeyLess(a1: Literal, b1: Literal, a2: Literal, b2: Literal) bool {
    if (!a1.eql(a2)) return a1.less(a2);
    return b1.less(b2);
}

fn canonicalEdgePair(u: Literal, v: Literal) struct { a: Literal, b: Literal } {
    return if (u.variable < v.variable) .{ .a = u, .b = v } else .{ .a = v, .b = u };
}

/// Verified exact 0-1 conflict graph built on a linear `Model`.
pub const ConflictGraph = struct {
    allocator: Allocator,
    source: model.Model,
    edges: []ConflictEdgeProof,
    unary_fixings: []UnaryFixProof,
    adj_offsets: []usize,
    adj_neighbors: []Literal,
    adj_edge_idx: []usize,

    pub fn deinit(cg: *ConflictGraph) void {
        for (cg.edges) |*e| e.deinit(cg.allocator);
        cg.allocator.free(cg.edges);
        cg.allocator.free(cg.unary_fixings);
        cg.allocator.free(cg.adj_offsets);
        cg.allocator.free(cg.adj_neighbors);
        cg.allocator.free(cg.adj_edge_idx);
        cg.source.deinit();
        cg.* = undefined;
    }

    pub fn matches(cg: *const ConflictGraph, m: *const model.Model) bool {
        return sameModel(&cg.source, m);
    }

    pub fn neighbors(cg: *const ConflictGraph, l: Literal) []const Literal {
        const idx = l.index();
        if (idx + 1 >= cg.adj_offsets.len) return &.{};
        return cg.adj_neighbors[cg.adj_offsets[idx]..cg.adj_offsets[idx + 1]];
    }

    pub fn hasConflict(cg: *const ConflictGraph, u: Literal, v: Literal) bool {
        return cg.edgeProof(u, v) != null;
    }

    pub fn edgeProof(cg: *const ConflictGraph, u: Literal, v: Literal) ?*const ConflictEdgeProof {
        if (u.variable == v.variable) return null;
        const idx = u.index();
        if (idx + 1 >= cg.adj_offsets.len) return null;
        const start = cg.adj_offsets[idx];
        const end = cg.adj_offsets[idx + 1];
        const nbrs = cg.adj_neighbors[start..end];
        // Binary search (sorted by `Literal.less`).
        var lo: usize = 0;
        var hi: usize = nbrs.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (nbrs[mid].eql(v)) return &cg.edges[cg.adj_edge_idx[start + mid]];
            if (nbrs[mid].less(v)) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// Independently re-verifies every unary fixing proof, every pairwise conflict edge proof,
    /// and CSR adjacency consistency against live `m`.
    pub fn verify(cg: *const ConflictGraph, m: *const model.Model) !bool {
        if (!cg.matches(m)) return false;
        validateLinearModel(m) catch return false;
        const n = m.variables.items.len;
        if (cg.adj_offsets.len != 2 * n + 1) return false;
        if (cg.adj_neighbors.len != 2 * cg.edges.len or cg.adj_edge_idx.len != 2 * cg.edges.len) return false;

        for (cg.unary_fixings) |*uf| {
            if (!try uf.verify(cg.allocator, m)) return false;
        }
        for (cg.edges, 0..) |*e, i| {
            if (!try e.verify(cg.allocator, m)) return false;
            if (i > 0) {
                const prev = cg.edges[i - 1];
                if (!edgeKeyLess(prev.a, prev.b, e.a, e.b)) return false;
            }
            const pa = cg.edgeProof(e.a, e.b) orelse return false;
            const pb = cg.edgeProof(e.b, e.a) orelse return false;
            if (pa != e or pb != e) return false;
        }
        return true;
    }
};

fn buildCsrFromEdges(
    g: Allocator,
    n: usize,
    edges: []const ConflictEdgeProof,
) !struct { offsets: []usize, neighbors: []Literal, edge_idx: []usize } {
    const num_lits = 2 * n;
    const offsets = try g.alloc(usize, num_lits + 1);
    var offsets_owned = true;
    errdefer if (offsets_owned) g.free(offsets);
    @memset(offsets, 0);

    for (edges) |e| {
        offsets[e.a.index() + 1] += 1;
        offsets[e.b.index() + 1] += 1;
    }
    for (0..num_lits) |i| offsets[i + 1] += offsets[i];

    const total = offsets[num_lits];
    const nbrs = try g.alloc(Literal, total);
    var nbrs_owned = true;
    errdefer if (nbrs_owned) g.free(nbrs);

    const eidx = try g.alloc(usize, total);
    var eidx_owned = true;
    errdefer if (eidx_owned) g.free(eidx);

    const cursor = try g.dupe(usize, offsets[0..num_lits]);
    defer g.free(cursor);

    for (edges, 0..) |e, idx| {
        const ia = e.a.index();
        nbrs[cursor[ia]] = e.b;
        eidx[cursor[ia]] = idx;
        cursor[ia] += 1;

        const ib = e.b.index();
        nbrs[cursor[ib]] = e.a;
        eidx[cursor[ib]] = idx;
        cursor[ib] += 1;
    }

    // Sort each literal's adjacency list by `Literal.less` so `edgeProof` binary search works cleanly.
    for (0..num_lits) |li| {
        const s = offsets[li];
        const e = offsets[li + 1];
        if (e - s <= 1) continue;
        // Insertion sort (small/moderate degree, zero extra allocation).
        var p = s + 1;
        while (p < e) : (p += 1) {
            const key_l = nbrs[p];
            const key_i = eidx[p];
            var q = p;
            while (q > s and key_l.less(nbrs[q - 1])) : (q -= 1) {
                nbrs[q] = nbrs[q - 1];
                eidx[q] = eidx[q - 1];
            }
            nbrs[q] = key_l;
            eidx[q] = key_i;
        }
    }

    offsets_owned = false;
    nbrs_owned = false;
    eidx_owned = false;
    return .{ .offsets = offsets, .neighbors = nbrs, .edge_idx = eidx };
}

fn edgeAlreadyPresent(edges: []const ConflictEdgeProof, a: Literal, b: Literal) bool {
    for (edges) |e| {
        if (e.a.eql(a) and e.b.eql(b)) return true;
    }
    return false;
}

fn sortAndDedupEdges(g: Allocator, list: *std.ArrayList(ConflictEdgeProof)) void {
    const items = list.items;
    if (items.len <= 1) return;
    std.sort.pdq(ConflictEdgeProof, items, {}, struct {
        fn less(_: void, x: ConflictEdgeProof, y: ConflictEdgeProof) bool {
            if (!x.a.eql(y.a)) return x.a.less(y.a);
            if (!x.b.eql(y.b)) return x.b.less(y.b);
            return @intFromEnum(x.origin) < @intFromEnum(y.origin);
        }
    }.less);
    var write: usize = 1;
    for (1..items.len) |read| {
        if (items[read].a.eql(items[write - 1].a) and items[read].b.eql(items[write - 1].b)) {
            items[read].deinit(g);
        } else {
            if (write != read) items[write] = items[read];
            write += 1;
        }
    }
    list.items.len = write;
}

fn addProbeImplicationEdges(
    g: Allocator,
    source: *const model.Model,
    base_eb: []const EffectiveVarBounds,
    edges: *std.ArrayList(ConflictEdgeProof),
    options: Options,
    start: i128,
    stats: ?*Stats,
) !usize {
    if (!options.probe_implications or options.max_probe_vars == 0 or options.max_probe_steps == 0) return 0;
    const n = source.variables.items.len;
    const m_rows = source.constraints.items.len;
    if (n == 0 or m_rows == 0) return 0;

    // Build variable -> incident rows CSR so probing only visits touched rows.
    const var_deg = try g.alloc(usize, n + 1);
    defer g.free(var_deg);
    @memset(var_deg, 0);
    for (source.constraints.items) |r| {
        for (r.terms) |t| {
            if (t.coefficient != 0) var_deg[t.variable + 1] += 1;
        }
    }
    for (0..n) |j| var_deg[j + 1] += var_deg[j];
    const inc_rows = try g.alloc(usize, var_deg[n]);
    defer g.free(inc_rows);
    const inc_cur = try g.dupe(usize, var_deg[0..n]);
    defer g.free(inc_cur);
    for (source.constraints.items, 0..) |r, r_idx| {
        for (r.terms) |t| {
            if (t.coefficient != 0) {
                inc_rows[inc_cur[t.variable]] = r_idx;
                inc_cur[t.variable] += 1;
            }
        }
    }

    const work_eb = try g.alloc(EffectiveVarBounds, n);
    defer g.free(work_eb);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(g);
    const in_queue = try g.alloc(bool, n);
    defer g.free(in_queue);

    var added: usize = 0;
    var probed_vars: usize = 0;

    for (0..n) |j| {
        if (!base_eb[j].is_zero_one) continue;
        if (probed_vars >= options.max_probe_vars) break;
        if (options.max_edges > 0 and edges.items.len >= options.max_edges) break;
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        probed_vars += 1;

        // Probe both `x_j = 1` (lit `(j, false)`) and `x_j = 0` (lit `(j, true)`).
        for ([_]bool{ false, true }) |neg| {
            if (options.max_edges > 0 and edges.items.len >= options.max_edges) break;
            if (budgetExceeded(options, start)) break;

            const lit_a = Literal{ .variable = j, .negated = neg };
            const val_a: R = if (neg) R.zero else R.one;

            @memcpy(work_eb, base_eb);
            @memset(in_queue, false);
            queue.clearRetainingCapacity();

            work_eb[j].lo = val_a;
            work_eb[j].hi = val_a;
            work_eb[j].has_lo = true;
            work_eb[j].has_hi = true;
            try queue.append(g, j);
            in_queue[j] = true;

            var qhead: usize = 0;
            var steps_done: usize = 0;
            var probe_infeas = false;
            const max_work = @min(n * 2, 64);

            // Step-by-step exact FBBT propagation starting from `val(lit_a) = 1`.
            // We record full ordered history of tightening steps (up to `max_probe_steps`)
            // so any implied 0-1 fixing `val(lit_b) = 0` has an exact self-contained replayable witness!
            var history: [8]ProbeStep = undefined;
            var hist_len: usize = 0;
            const cap_steps = @min(options.max_probe_steps, history.len);

            while (qhead < queue.items.len and steps_done < max_work and hist_len < cap_steps and !probe_infeas) {
                const v_cur = queue.items[qhead];
                qhead += 1;
                in_queue[v_cur] = false;
                steps_done += 1;

                const touched = inc_rows[var_deg[v_cur]..var_deg[v_cur + 1]];
                for (touched) |r_idx| {
                    if (hist_len >= cap_steps or probe_infeas) break;
                    const row = source.constraints.items[r_idx];
                    if (row.terms.len > 16) continue; // Keep probing crisp and fast.

                    for ([_]RowSign{ .upper, .lower }) |sgn| {
                        if (hist_len >= cap_steps or probe_infeas) break;
                        const bound_val = if (sgn == .upper) row.upper else row.lower;
                        if (!std.math.isFinite(bound_val)) continue;

                        for (row.terms) |t| {
                            if (hist_len >= cap_steps or probe_infeas) break;
                            if (t.variable == j or t.coefficient == 0) continue;
                            const k = t.variable;
                            const derived = implyBoundFromRow(row, sgn, k, work_eb) catch continue;
                            const tightened = if (derived.is_lower)
                                (!work_eb[k].has_lo or rationalGreater(derived.bound, work_eb[k].lo))
                            else
                                (!work_eb[k].has_hi or rationalLess(derived.bound, work_eb[k].hi));
                            if (!tightened) continue;

                            const st = ProbeStep{
                                .row_idx = r_idx,
                                .sign = sgn,
                                .variable = k,
                                .is_lower = derived.is_lower,
                                .bound = derived.bound,
                            };
                            history[hist_len] = st;
                            hist_len += 1;

                            if (derived.is_lower) {
                                work_eb[k].lo = derived.bound;
                                work_eb[k].has_lo = true;
                            } else {
                                work_eb[k].hi = derived.bound;
                                work_eb[k].has_hi = true;
                            }

                            if (work_eb[k].has_lo and work_eb[k].has_hi and rationalLess(work_eb[k].hi, work_eb[k].lo)) {
                                probe_infeas = true;
                                break;
                            }

                            // If `k` is another unfixed 0-1 variable and got fixed to 0 or 1,
                            // we proved `val(lit_a) = 1 => val(lit_b) = 0`!
                            if (base_eb[k].is_zero_one and work_eb[k].has_lo and work_eb[k].has_hi and (work_eb[k].lo.eql(work_eb[k].hi) catch false)) {
                                // `work_eb[k]` fixed to `0` -> conflict with `(k, false)` (`x_k = 1`).
                                // `work_eb[k]` fixed to `1` -> conflict with `(k, true)` (`x_k = 0`).
                                const lit_b = Literal{ .variable = k, .negated = (work_eb[k].lo.num == 1) };
                                const pair = canonicalEdgePair(lit_a, lit_b);
                                if (!edgeAlreadyPresent(edges.items, pair.a, pair.b)) {
                                    if (options.max_edges == 0 or edges.items.len < options.max_edges) {
                                        const steps_copy = try g.dupe(ProbeStep, history[0..hist_len]);
                                        var steps_owned = true;
                                        errdefer if (steps_owned) g.free(steps_copy);

                                        const edge = ConflictEdgeProof{
                                            .a = pair.a,
                                            .b = pair.b,
                                            .origin = .probe,
                                            .row_idx = st.row_idx,
                                            .sign = st.sign,
                                            .row_lower_activity = R.zero,
                                            .row_rhs = R.zero,
                                            .weight_a = R.zero,
                                            .weight_b = R.zero,
                                            .probe_steps = steps_copy,
                                            .probe_from_b = pair.b.eql(lit_a),
                                        };
                                        // Verify self-contained replay BEFORE adding!
                                        if (try edge.verify(g, source)) {
                                            try edges.append(g, edge);
                                            steps_owned = false;
                                            added += 1;
                                        } else {
                                            g.free(steps_copy);
                                            steps_owned = false;
                                        }
                                    }
                                }
                            }

                            if (!in_queue[k]) {
                                try queue.append(g, k);
                                in_queue[k] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    return added;
}

/// Build and independently verify an exact 0-1 `ConflictGraph` on linear `Model` `m`.
/// Clones `m` before any `Clock.now` callback and fails closed with `error.SourceMutated`
/// if `m` changes during callback execution.
pub fn buildGraph(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !ConflictGraph {
    @setFloatMode(.strict);
    if (stats) |s| s.graph_builds += 1;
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
    const n = source.variables.items.len;
    if (GuardedClock.upstreamExpired(options.clock)) {
        const edges = try g.alloc(ConflictEdgeProof, 0);
        errdefer g.free(edges);
        const unaries = try g.alloc(UnaryFixProof, 0);
        errdefer g.free(unaries);
        const csr = try buildCsrFromEdges(g, n, edges);
        source_owned = false;
        if (stats) |s| s.stopped_budget += 1;
        return .{
            .allocator = g,
            .source = source,
            .edges = edges,
            .unary_fixings = unaries,
            .adj_offsets = csr.offsets,
            .adj_neighbors = csr.neighbors,
            .adj_edge_idx = csr.edge_idx,
        };
    }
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

    var edges: std.ArrayList(ConflictEdgeProof) = .empty;
    defer {
        for (edges.items) |*e| e.deinit(g);
        edges.deinit(g);
    }
    var unaries: std.ArrayList(UnaryFixProof) = .empty;
    defer unaries.deinit(g);

    const LitWeight = struct { lit: Literal, w: R };
    var row_lits: std.ArrayList(LitWeight) = .empty;
    defer row_lits.deinit(g);

    const seen_unary = try g.alloc(bool, 2 * n);
    defer g.free(seen_unary);
    @memset(seen_unary, false);

    // 1. Direct exact row lower-activity conflicts (`origin = .row`) and unary fixings.
    var row_edges_count: usize = 0;
    const upstream_expired = GuardedClock.upstreamExpired(options.clock);
    if (upstream_expired) {
        if (stats) |s| s.stopped_budget += 1;
    } else for (source.constraints.items, 0..) |row, r_idx| {
        if (options.max_edges > 0 and edges.items.len >= options.max_edges) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (stats) |s| s.rows_scanned += 1;

        for ([_]RowSign{ .upper, .lower }) |sgn| {
            if (options.max_edges > 0 and edges.items.len >= options.max_edges) break;
            const raw_bnd = if (sgn == .upper) row.upper else row.lower;
            if (!std.math.isFinite(raw_bnd)) continue;

            const rhs = canonicalRowBounds(row, sgn) catch |err| {
                if (stats) |s| {
                    if (err == error.Overflow) s.skipped_domain += 1;
                }
                continue;
            };
            const l_row = computeRowLowerActivity(row, sgn, eb) catch |err| {
                if (stats) |s| {
                    if (err == error.UnboundedActivity) s.skipped_unbounded += 1 else s.skipped_domain += 1;
                }
                continue;
            };

            row_lits.clearRetainingCapacity();
            var row_ok = true;
            for (row.terms) |t| {
                if (t.coefficient == 0) continue;
                if (!eb[t.variable].is_zero_one) continue;
                const cf = rowCoeffOf(row, sgn, t.variable) catch {
                    row_ok = false;
                    break;
                };
                if (cf.num == 0) continue;
                // Deduplicate in case row had multiple terms for same variable.
                var dup = false;
                for (row_lits.items) |prev| {
                    if (prev.lit.variable == t.variable) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const lit = Literal{ .variable = t.variable, .negated = (cf.num < 0) };
                const w = literalWeightForCoeff(cf, lit) orelse {
                    row_ok = false;
                    break;
                };
                try row_lits.append(g, .{ .lit = lit, .w = w });
            }
            if (!row_ok or row_lits.items.len == 0) continue;

            // Sort descending by penalty weight `w` (ties by ascending `lit.index()`).
            std.sort.pdq(LitWeight, row_lits.items, {}, struct {
                fn less(_: void, a: LitWeight, b: LitWeight) bool {
                    if (rationalGreater(a.w, b.w)) return true;
                    if (rationalLess(a.w, b.w)) return false;
                    return a.lit.less(b.lit);
                }
            }.less);

            // Check unary fixings (`L_row + w_i > rhs`).
            for (row_lits.items) |lw| {
                const s1 = l_row.add(lw.w) catch break;
                if (!rationalGreater(s1, rhs)) break;
                const li = lw.lit.index();
                if (!seen_unary[li]) {
                    seen_unary[li] = true;
                    try unaries.append(g, .{
                        .literal = lw.lit,
                        .row_idx = r_idx,
                        .sign = sgn,
                        .row_lower_activity = l_row,
                        .row_rhs = rhs,
                        .weight = lw.w,
                    });
                }
            }

            // Check pairwise conflicts (`L_row + w_p + w_q > rhs`).
            if (row_lits.items.len < 2) continue;
            const top2 = (l_row.add(row_lits.items[0].w) catch continue).add(row_lits.items[1].w) catch continue;
            if (!rationalGreater(top2, rhs)) continue;

            outer: for (0..row_lits.items.len) |p| {
                const lp = row_lits.items[p];
                const l_plus_p = l_row.add(lp.w) catch continue;
                for (p + 1..row_lits.items.len) |q| {
                    if (options.max_edges > 0 and edges.items.len >= options.max_edges) break :outer;
                    const lq = row_lits.items[q];
                    const total = l_plus_p.add(lq.w) catch continue;
                    if (!rationalGreater(total, rhs)) break;
                    const pair = canonicalEdgePair(lp.lit, lq.lit);
                    const wa = if (pair.a.eql(lp.lit)) lp.w else lq.w;
                    const wb = if (pair.a.eql(lp.lit)) lq.w else lp.w;
                    try edges.append(g, .{
                        .a = pair.a,
                        .b = pair.b,
                        .origin = .row,
                        .row_idx = r_idx,
                        .sign = sgn,
                        .row_lower_activity = l_row,
                        .row_rhs = rhs,
                        .weight_a = wa,
                        .weight_b = wb,
                    });
                    row_edges_count += 1;
                }
            }
        }
    }

    sortAndDedupEdges(g, &edges);
    const dedup_row_edges = edges.items.len;

    // 2. Bounded exact FBBT probing implications (`origin = .probe`).
    if (!upstream_expired) {
        const probe_added = try addProbeImplicationEdges(g, &source, eb, &edges, options, start, stats);
        if (probe_added > 0) sortAndDedupEdges(g, &edges);
    }

    const edges_owned = try edges.toOwnedSlice(g);
    var edges_owned_flag = true;
    errdefer if (edges_owned_flag) {
        for (edges_owned) |*e| e.deinit(g);
        g.free(edges_owned);
    };

    const unary_owned = try unaries.toOwnedSlice(g);
    var unary_owned_flag = true;
    errdefer if (unary_owned_flag) g.free(unary_owned);

    const csr = try buildCsrFromEdges(g, n, edges_owned);
    var csr_owned = true;
    errdefer if (csr_owned) {
        g.free(csr.offsets);
        g.free(csr.neighbors);
        g.free(csr.edge_idx);
    };

    var cg = ConflictGraph{
        .allocator = g,
        .source = source,
        .edges = edges_owned,
        .unary_fixings = unary_owned,
        .adj_offsets = csr.offsets,
        .adj_neighbors = csr.neighbors,
        .adj_edge_idx = csr.edge_idx,
    };
    source_owned = false;
    edges_owned_flag = false;
    unary_owned_flag = false;
    csr_owned = false;
    errdefer cg.deinit();

    if (stats) |s| s.build_ns +|= elapsed(options, start);

    const v_start = stamp(options);
    const ok = cg.verify(&cg.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidConflictProof;

    if (GuardedClock.upstreamMutated(options.clock) or !cg.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    if (stats) |s| {
        s.row_edges += dedup_row_edges;
        s.probe_edges += cg.edges.len -| dedup_row_edges;
        s.unary_fixings += cg.unary_fixings.len;
    }
    return cg;
}

/// Self-contained proof of a conflict-clique cut `sum_{l in Q} val(l, x) <= 1` (`|Q| >= 3`),
/// storing exact `+1/-1` terms `sum c_j x_j <= 1 - #{negated}` and every pairwise `ConflictEdgeProof`.
pub const CliqueProof = struct {
    allocator: Allocator,
    source: model.Model,
    literals: []Literal,
    edge_proofs: []ConflictEdgeProof,
    terms: []model.Term,
    rhs: f64,

    pub fn deinit(p: *CliqueProof) void {
        for (p.edge_proofs) |*e| e.deinit(p.allocator);
        p.allocator.free(p.edge_proofs);
        p.allocator.free(p.literals);
        p.allocator.free(p.terms);
        p.source.deinit();
        p.* = undefined;
    }

    pub fn matches(p: *const CliqueProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently verifies that:
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. `literals.len >= 3`, sorted strictly ascending by `variable`, all eligible 0-1 vars;
    /// 3. All `k*(k-1)/2` pairwise `edge_proofs` match `(literals[i], literals[j])` and verify against `m`;
    /// 4. `terms` and `rhs` match the exact `(+1 / -1)` binary64 inequality `sum c_j x_j <= 1 - n_neg`
    ///    with zero dropped terms and exact canonical shift when all lower bounds are finite.
    pub fn verify(p: *const CliqueProof, m: *const model.Model) !bool {
        @setFloatMode(.strict);
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        const k = p.literals.len;
        if (k < 3 or p.terms.len != k) return false;
        const expected_edges = k * (k - 1) / 2;
        if (p.edge_proofs.len != expected_edges) return false;

        var n_neg: i64 = 0;
        for (p.literals, p.terms, 0..) |lit, term, idx| {
            if (lit.variable >= n) return false;
            if (idx > 0 and lit.variable <= p.literals[idx - 1].variable) return false;
            if (!(isZeroOneVariable(m.variables.items[lit.variable]) catch return false)) return false;
            const expected_coeff: f64 = if (lit.negated) -1.0 else 1.0;
            if (term.variable != lit.variable or term.coefficient != expected_coeff) return false;
            if (lit.negated) n_neg += 1;
        }
        const expected_rhs: f64 = @floatFromInt(1 - n_neg);
        if (p.rhs != expected_rhs or !std.math.isFinite(p.rhs)) return false;

        // Verify all `k*(k-1)/2` pairwise conflict edge proofs directly against `m`.
        var e_idx: usize = 0;
        for (0..k) |i| {
            for (i + 1..k) |j| {
                const ep = &p.edge_proofs[e_idx];
                e_idx += 1;
                if (!ep.a.eql(p.literals[i]) or !ep.b.eql(p.literals[j])) return false;
                if (!try ep.verify(p.allocator, m)) return false;
            }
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

fn buildCliqueProofFromSnapshot(
    g: Allocator,
    source: *const model.Model,
    graph: *const ConflictGraph,
    clique_literals: []const Literal,
    options: Options,
    stats: ?*Stats,
) !CliqueProof {
    const k = clique_literals.len;
    if (k < 3) return error.InvalidClique;

    const lits_sorted = try g.dupe(Literal, clique_literals);
    var lits_owned = true;
    errdefer if (lits_owned) g.free(lits_sorted);

    std.sort.pdq(Literal, lits_sorted, {}, struct {
        fn less(_: void, a: Literal, b: Literal) bool {
            return a.less(b);
        }
    }.less);

    for (lits_sorted, 0..) |l, i| {
        if (l.variable >= source.variables.items.len) return error.InvalidClique;
        if (i > 0 and l.variable == lits_sorted[i - 1].variable) return error.InvalidClique;
    }

    const num_edges = k * (k - 1) / 2;
    const edge_proofs = try g.alloc(ConflictEdgeProof, num_edges);
    var initialized_edges: usize = 0;
    var edges_owned = true;
    errdefer if (edges_owned) {
        for (edge_proofs[0..initialized_edges]) |*ep| ep.deinit(g);
        g.free(edge_proofs);
    };

    for (0..k) |i| {
        for (i + 1..k) |j| {
            const src_ep = graph.edgeProof(lits_sorted[i], lits_sorted[j]) orelse return error.InvalidClique;
            edge_proofs[initialized_edges] = try src_ep.clone(g);
            initialized_edges += 1;
        }
    }

    const terms = try g.alloc(model.Term, k);
    var terms_owned = true;
    errdefer if (terms_owned) g.free(terms);

    var n_neg: i64 = 0;
    for (lits_sorted, terms) |l, *t| {
        t.* = .{ .variable = l.variable, .coefficient = if (l.negated) -1.0 else 1.0 };
        if (l.negated) n_neg += 1;
    }
    const rhs: f64 = @floatFromInt(1 - n_neg);

    var src_clone = try source.clone(g);
    var src_clone_owned = true;
    errdefer if (src_clone_owned) src_clone.deinit();

    var proof = CliqueProof{
        .allocator = g,
        .source = src_clone,
        .literals = lits_sorted,
        .edge_proofs = edge_proofs,
        .terms = terms,
        .rhs = rhs,
    };
    src_clone_owned = false;
    lits_owned = false;
    edges_owned = false;
    terms_owned = false;
    errdefer proof.deinit();

    const v_start = stamp(options);
    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
    if (!ok) return error.InvalidCliqueProof;
    return proof;
}

/// Construct and verify a self-contained `CliqueProof` for `clique_literals` (`len >= 3`)
/// using `graph` against authoritative `Model` `m`. Rejects `Clock.now` source mutations.
pub fn buildCliqueProof(
    g: Allocator,
    graph: *const ConflictGraph,
    m: *const model.Model,
    clique_literals: []const Literal,
    options: Options,
    stats: ?*Stats,
) !CliqueProof {
    var snapshot = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer snapshot.deinit();

    const lits_snap = try g.dupe(Literal, clique_literals);
    defer g.free(lits_snap);

    const start = stamp(options);
    if (!graph.matches(&snapshot)) {
        if (stats) |s| {
            s.separate_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.SourceMutated;
    }

    var proof = buildCliqueProofFromSnapshot(g, &snapshot, graph, lits_snap, options, stats) catch |err| {
        if (stats) |s| s.separate_ns +|= elapsed(options, start);
        return err;
    };
    errdefer proof.deinit();
    if (stats) |s| s.separate_ns +|= elapsed(options, start);

    if (!proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    return proof;
}

fn rowTermsEqual(a: []const model.Term, b: []const model.Term) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
    }
    return true;
}

const BkContext = struct {
    graph: *const ConflictGraph,
    cands: []const Literal,
    weights: []const f64,
    adj_mask: []const u32, // bitmask over `cands` (`len <= 32`)
    best_mask: u32 = 0,
    best_weight: f64 = 0,
    nodes_left: usize,

    fn recurse(ctx: *BkContext, cur_mask: u32, cur_w: f64, avail_mask: u32, rem_upper: f64) void {
        if (cur_w > ctx.best_weight and @popCount(cur_mask) >= 2) {
            ctx.best_weight = cur_w;
            ctx.best_mask = cur_mask;
        }
        if (avail_mask == 0 or ctx.nodes_left == 0) return;
        if (cur_w + rem_upper <= ctx.best_weight + 1e-12) return;

        var m = avail_mask;
        var rem = rem_upper;
        while (m != 0 and ctx.nodes_left > 0) {
            if (cur_w + rem <= ctx.best_weight + 1e-12) break;
            const bit_idx: u5 = @intCast(@ctz(m));
            const bit: u32 = @as(u32, 1) << bit_idx;
            m &= ~bit;
            rem -= ctx.weights[bit_idx];

            ctx.nodes_left -= 1;
            const next_avail = m & ctx.adj_mask[bit_idx];
            var next_upper: f64 = 0;
            var tmp = next_avail;
            while (tmp != 0) {
                const bi: u5 = @intCast(@ctz(tmp));
                tmp &= ~(@as(u32, 1) << bi);
                next_upper += ctx.weights[bi];
            }
            ctx.recurse(cur_mask | bit, cur_w + ctx.weights[bit_idx], next_avail, next_upper);
        }
    }
};

fn exactCliqueViolation(terms: []const model.Term, rhs: f64, x_lp: []const f64, min_viol: f64) bool {
    var diff = cert.Sum{};
    for (terms) |t| diff.add(t.coefficient, x_lp[t.variable]);
    diff.add(-rhs, 1);
    diff.add(-min_viol, 1);
    return diff.valid and !diff.negative and !diff.zero();
}

/// Separate violated conflict-clique cuts (`|Q| >= 3`) using prebuilt `graph` and optimal `lp`,
/// atomically committing verified cuts into `m.constraints`.
/// Validates finite `lp.x` (`error.InvalidSourceLp`) and rejects `Clock.now` mutations (`error.SourceMutated`).
pub fn separateWithGraph(
    m: *model.Model,
    graph: *const ConflictGraph,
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
    const graph_compatible_pre = isNodeRestrictionOf(&graph.source, &snapshot);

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
    if (lp_status_snap != .optimal or x_lp_snap.len != n or !lp_source_matched_pre or !lp_x_finite or !graph_compatible_pre) {
        if (stats) |s| {
            s.separate_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidSourceLp;
    }

    if (limit == 0 or graph.edges.len == 0) {
        if (stats) |s| s.separate_ns +|= elapsed(options, start);
        if (!sameModel(&snapshot, m) or !sameModel(&snapshot, &lp.source) or lp.status != lp_status_snap or !sameF64Slice(x_lp_snap, lp.x)) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return 0;
    }

    // Collect active literals with `val(l, x_lp) > min_literal_value` and degree >= 2.
    const ActiveLit = struct { lit: Literal, val: f64 };
    var seeds: std.ArrayList(ActiveLit) = .empty;
    defer seeds.deinit(g);

    for (0..n) |j| {
        if (snapshot.variables.items[j].kind == .continuous) continue;
        for ([_]bool{ false, true }) |neg| {
            const lit = Literal{ .variable = j, .negated = neg };
            if (graph.neighbors(lit).len < 2) continue;
            const lv = lit.evalF64(x_lp_snap);
            if (lv > options.min_literal_value) {
                try seeds.append(g, .{ .lit = lit, .val = lv });
            }
        }
    }

    // Deterministic descending order by `val` (ties by ascending `lit.index()`).
    std.sort.pdq(ActiveLit, seeds.items, {}, struct {
        fn less(_: void, a: ActiveLit, b: ActiveLit) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.lit.less(b.lit);
        }
    }.less);

    var staged_rows: std.ArrayList(model.Row) = .empty;
    defer {
        for (staged_rows.items) |r| g.free(r.terms);
        staged_rows.deinit(g);
    }

    var cand_lits: std.ArrayList(ActiveLit) = .empty;
    defer cand_lits.deinit(g);
    var clique_buf: std.ArrayList(Literal) = .empty;
    defer clique_buf.deinit(g);

    const bk_cap: usize = @min(options.max_bk_candidates, 32);

    for (seeds.items) |seed| {
        if (staged_rows.items.len >= limit) break;
        if (budgetExceeded(options, start)) {
            if (stats) |s| s.stopped_budget += 1;
            break;
        }
        if (stats) |s| s.attempted += 1;

        cand_lits.clearRetainingCapacity();
        for (graph.neighbors(seed.lit)) |nb| {
            const v = nb.evalF64(x_lp_snap);
            if (v > options.min_literal_value) {
                try cand_lits.append(g, .{ .lit = nb, .val = v });
            }
        }
        if (cand_lits.items.len < 2) continue;

        std.sort.pdq(ActiveLit, cand_lits.items, {}, struct {
            fn less(_: void, a: ActiveLit, b: ActiveLit) bool {
                if (a.val != b.val) return a.val > b.val;
                return a.lit.less(b.lit);
            }
        }.less);

        // Quick upper-bound skip: sum of all neighbors + seed must exceed `1 + min_violation`.
        var sum_all: f64 = seed.val;
        for (cand_lits.items) |cl| sum_all += cl.val;
        if (sum_all <= 1.0 + options.min_violation) continue;

        clique_buf.clearRetainingCapacity();
        try clique_buf.append(g, seed.lit);

        // 1. Bounded exact Bron-Kerbosch over top `bk_cap` fractional neighbors.
        const k_bk = @min(cand_lits.items.len, bk_cap);
        var bk_lits: [32]Literal = undefined;
        var bk_w: [32]f64 = undefined;
        var bk_adj: [32]u32 = undefined;
        var total_w: f64 = 0;
        for (0..k_bk) |i| {
            bk_lits[i] = cand_lits.items[i].lit;
            bk_w[i] = cand_lits.items[i].val;
            bk_adj[i] = 0;
            total_w += bk_w[i];
        }
        for (0..k_bk) |i| {
            for (i + 1..k_bk) |j| {
                if (graph.hasConflict(bk_lits[i], bk_lits[j])) {
                    bk_adj[i] |= @as(u32, 1) << @as(u5, @intCast(j));
                    bk_adj[j] |= @as(u32, 1) << @as(u5, @intCast(i));
                }
            }
        }
        const all_mask: u32 = if (k_bk == 32) std.math.maxInt(u32) else (@as(u32, 1) << @as(u5, @intCast(k_bk))) - 1;
        var bk = BkContext{
            .graph = graph,
            .cands = bk_lits[0..k_bk],
            .weights = bk_w[0..k_bk],
            .adj_mask = bk_adj[0..k_bk],
            .nodes_left = options.max_bk_nodes,
        };
        bk.recurse(0, 0, all_mask, total_w);

        if (bk.best_mask != 0) {
            var bm = bk.best_mask;
            while (bm != 0) {
                const bi: u5 = @intCast(@ctz(bm));
                bm &= ~(@as(u32, 1) << bi);
                try clique_buf.append(g, bk_lits[bi]);
            }
        } else {
            // Greedy fallback if Bron-Kerbosch didn't hit >=2 neighbors (e.g. budget=0).
            for (cand_lits.items) |cl| {
                var ok_all = true;
                for (clique_buf.items) |existing| {
                    if (!graph.hasConflict(existing, cl.lit)) {
                        ok_all = false;
                        break;
                    }
                }
                if (ok_all) try clique_buf.append(g, cl.lit);
            }
        }

        // 2. Extend clique greedily to maximal over remaining neighbors (including zero-LP literals for stronger lifting!).
        for (graph.neighbors(seed.lit)) |nb| {
            var already = false;
            var ok_all = true;
            for (clique_buf.items) |existing| {
                if (existing.eql(nb)) {
                    already = true;
                    break;
                }
                if (!graph.hasConflict(existing, nb)) {
                    ok_all = false;
                    break;
                }
            }
            if (!already and ok_all) {
                try clique_buf.append(g, nb);
            }
        }

        if (clique_buf.items.len < 3) continue;

        // Build and independently verify `CliqueProof` against `&graph.source`!
        var proof = buildCliqueProofFromSnapshot(g, &graph.source, graph, clique_buf.items, options, stats) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            continue;
        };
        defer proof.deinit();

        if (!exactCliqueViolation(proof.terms, proof.rhs, x_lp_snap, options.min_violation)) continue;

        // Deduplicate against existing rows and already staged cuts.
        var dup = false;
        for (snapshot.constraints.items) |prev| {
            if (!std.math.isFinite(prev.lower) and prev.upper == proof.rhs and rowTermsEqual(prev.terms, proof.terms)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            for (staged_rows.items) |prev| {
                if (prev.upper == proof.rhs and rowTermsEqual(prev.terms, proof.terms)) {
                    dup = true;
                    break;
                }
            }
        }
        if (dup) continue;

        const terms_copy = try g.dupe(model.Term, proof.terms);
        var terms_owned = true;
        errdefer if (terms_owned) g.free(terms_copy);
        try staged_rows.append(g, .{
            .terms = terms_copy,
            .lower = -model.inf,
            .upper = proof.rhs,
        });
        terms_owned = false;

        if (stats) |s| s.max_clique_size = @max(s.max_clique_size, proof.literals.len);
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

/// Convenience one-shot clique cut separator: builds a verified `ConflictGraph` on `m`
/// and runs `separateWithGraph`.
pub fn separate(
    m: *model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: ?*Stats,
) !usize {
    const g = m.allocator;
    var cg = try buildGraph(g, m, options, stats);
    defer cg.deinit();
    return separateWithGraph(m, &cg, lp, limit, options, stats);
}

/// Apply proven global unary fixings from `graph` to `m` (OOM-atomic).
pub fn applyUnaryFixings(
    graph: *const ConflictGraph,
    m: *model.Model,
    stats: ?*Stats,
) !PropagationStatus {
    if (!isNodeRestrictionOf(&graph.source, m)) return error.SourceMutated;
    if (graph.unary_fixings.len == 0) return .unchanged;

    const g = m.allocator;
    const n = m.variables.items.len;
    const new_lo = try g.alloc(f64, n);
    defer g.free(new_lo);
    const new_hi = try g.alloc(f64, n);
    defer g.free(new_hi);
    for (m.variables.items, 0..) |v, j| {
        new_lo[j] = v.lower;
        new_hi[j] = v.upper;
    }

    var tightened = false;
    for (graph.unary_fixings) |uf| {
        const j = uf.literal.variable;
        // `val(literal) = 0`: if `!negated` => `x_j = 0`; if `negated` => `x_j = 1`.
        const target: f64 = if (uf.literal.negated) 1.0 else 0.0;
        if (target < new_lo[j] or target > new_hi[j]) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
        if (new_lo[j] != target or new_hi[j] != target) {
            new_lo[j] = target;
            new_hi[j] = target;
            tightened = true;
            if (stats) |s| s.propagated_fixings += 1;
        }
    }

    if (!tightened) return .unchanged;
    // Non-allocating atomic commit.
    for (m.variables.items, new_lo, new_hi) |*v, lo, hi| {
        v.lower = lo;
        v.upper = hi;
    }
    return .tightened;
}

/// Exact zero-tolerance node-local conflict implication propagation (`val(l) = 1 => val(nb) = 0`).
/// OOM-atomic: stages all bound updates before mutating `node_model`.
/// Returns `.infeasible` if proven implications contradict node bounds, `.tightened` if any
/// binary bound was newly fixed, or `.unchanged` otherwise.
pub fn propagateNode(
    graph: *const ConflictGraph,
    node_model: *model.Model,
    stats: ?*Stats,
) !PropagationStatus {
    if (!isNodeRestrictionOf(&graph.source, node_model)) return error.SourceMutated;
    if (stats) |s| s.propagations += 1;
    const n = node_model.variables.items.len;
    if (n == 0 or graph.edges.len == 0) return .unchanged;

    const g = node_model.allocator;
    const new_lo = try g.alloc(f64, n);
    defer g.free(new_lo);
    const new_hi = try g.alloc(f64, n);
    defer g.free(new_hi);

    var queue: std.ArrayList(Literal) = .empty;
    defer queue.deinit(g);
    const queued = try g.alloc(bool, 2 * n);
    defer g.free(queued);
    @memset(queued, false);

    // Seed queue with all currently fixed 0-1 variables in deterministic ascending order.
    for (node_model.variables.items, 0..) |v, j| {
        new_lo[j] = v.lower;
        new_hi[j] = v.upper;
        if (v.lower > v.upper) {
            if (stats) |s| s.propagated_cutoffs += 1;
            return .infeasible;
        }
        if (v.kind == .continuous) continue;
        if (v.lower == 1.0 and v.upper == 1.0) {
            const lit = Literal{ .variable = j, .negated = false };
            if (!queued[lit.index()]) {
                try queue.append(g, lit);
                queued[lit.index()] = true;
            }
        } else if (v.lower == 0.0 and v.upper == 0.0) {
            const lit = Literal{ .variable = j, .negated = true };
            if (!queued[lit.index()]) {
                try queue.append(g, lit);
                queued[lit.index()] = true;
            }
        }
    }

    var fixings: usize = 0;
    var head: usize = 0;
    while (head < queue.items.len) {
        const cur = queue.items[head];
        head += 1;
        for (graph.neighbors(cur)) |nb| {
            // `val(cur) = 1 => val(nb) = 0`:
            // if `!nb.negated` => `x_{nb.variable} = 0`; if `nb.negated` => `x_{nb.variable} = 1`.
            const j = nb.variable;
            const forced_val: f64 = if (nb.negated) 1.0 else 0.0;
            if (forced_val < new_lo[j] or forced_val > new_hi[j]) {
                if (stats) |s| s.propagated_cutoffs += 1;
                return .infeasible;
            }
            if (new_lo[j] != forced_val or new_hi[j] != forced_val) {
                new_lo[j] = forced_val;
                new_hi[j] = forced_val;
                fixings += 1;
                const implied_true = nb.complement();
                if (!queued[implied_true.index()]) {
                    try queue.append(g, implied_true);
                    queued[implied_true.index()] = true;
                }
            }
        }
    }

    if (fixings == 0) return .unchanged;
    // Non-allocating atomic commit.
    for (node_model.variables.items, new_lo, new_hi) |*v, lo, hi| {
        v.lower = lo;
        v.upper = hi;
    }
    if (stats) |s| s.propagated_fixings += fixings;
    return .tightened;
}
