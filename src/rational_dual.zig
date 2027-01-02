//! Checked exact-rational LP dual lower bound and Farkas infeasibility
//! certification over linear source Models.
//! Builds directly on rational_basis (checked i128 arithmetic): zero silent
//! overflow, zero floating-point tolerance, fail-closed on non-linear,
//! non-finite, singular, overflowed, unbounded, or mutated source inputs.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const rb = @import("rational_basis.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source mutations during observations are detected after the
/// final callback and fail closed with error.SourceMutated.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const Options = struct {
    max_structural: usize = 128,
    clock: ?Clock = null,
};

pub const Stats = struct {
    dual_attempted: usize = 0,
    dual_certified: usize = 0,
    dual_from_basis: usize = 0,
    dual_from_candidate: usize = 0,
    farkas_attempted: usize = 0,
    farkas_certified: usize = 0,
    farkas_from_bounds: usize = 0,
    farkas_from_basis: usize = 0,
    farkas_from_candidate: usize = 0,
    rejected_source: usize = 0,
    stopped_budget: usize = 0,
    rejected_basis: usize = 0,
    rejected_domain: usize = 0,
    rejected_unbounded: usize = 0,
    rejected_invalid: usize = 0,
    max_structural: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    certify_ns: u64 = 0,
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

fn checkClock(o: Options, stats: ?*Stats) !void {
    if (GuardedClock.upstreamMutated(o.clock)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(o.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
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

fn noteFailure(stats: ?*Stats, err: anyerror) void {
    const s = stats orelse return;
    switch (err) {
        error.NotLinear, error.SourceMutated, error.StaleContext, error.UnsupportedStatus, error.InvalidBounds, error.InvalidTerm, error.NonFinite, error.UnrepresentableCoefficient => s.rejected_source += 1,
        error.InvalidBasis, error.StaleBasis, error.SingularBasis, error.InvalidTarget, error.TargetNotBasic, error.InvalidRecovery => s.rejected_basis += 1,
        error.Overflow, error.UnrepresentableDyadic, error.UnrepresentableFloat, error.DimensionLimit, error.DimensionOverflow => s.rejected_domain += 1,
        error.UnboundedReducedCost, error.UnboundedFarkas => s.rejected_unbounded += 1,
        error.InvalidDualSign, error.DimensionMismatch, error.InvalidRational, error.ZeroDenominator, error.NoContradiction, error.InvalidCertificate => s.rejected_invalid += 1,
        else => {},
    }
}

fn recordElapsed(stats: ?*Stats, options: Options, start: i128) void {
    const dt = elapsed(options, start);
    if (stats) |s| s.certify_ns +|= dt;
}

fn failWithClock(stats: ?*Stats, options: Options, start: i128, err: anyerror) void {
    recordElapsed(stats, options, start);
    noteFailure(stats, err);
}

fn cloneSnapshot(g: Allocator, m: *const model.Model, stats: ?*Stats) !model.Model {
    return m.clone(g) catch |err| {
        noteFailure(stats, err);
        return err;
    };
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

/// Certified exact-rational LP dual bound on a linear Model.
///
/// In extremum's Model convention, variables store normalized minimization costs
/// (`min c^T x + objective_offset`), while `objective_sense` records the source
/// sense (`.minimize` or `.maximize`).
/// - `exact_bound` / `lower_bound` bound the normalized minimization objective
///   from below: `lower_bound <= exact_bound <= c^T x + objective_offset`.
/// - `source_exact_bound` / `source_bound` express the exact bound and outward
///   binary64 bound in the source objective sense:
///   - `.minimize`: `source_bound <= source_exact_bound <= +(c^T x + offset)`.
///   - `.maximize`: `-(c^T x + offset) <= source_exact_bound <= source_bound`.
pub const DualBound = struct {
    allocator: Allocator,
    source: model.Model,
    sense: model.ObjectiveSense,
    y: []R,
    rc: []R,
    exact_bound: R,
    lower_bound: f64,
    source_exact_bound: R,
    source_bound: f64,
    reduced_dimension: usize = 0,

    pub fn deinit(d: *DualBound) void {
        d.source.deinit();
        d.allocator.free(d.y);
        d.allocator.free(d.rc);
        d.* = undefined;
    }

    pub fn matches(d: *const DualBound, m: *const model.Model) bool {
        return sameModel(&d.source, m);
    }

    pub fn payload(d: *const DualBound) usize {
        var size = (d.y.len + d.rc.len) * @sizeOf(R);
        size += d.source.variables.capacity * @sizeOf(model.Variable) + d.source.constraints.capacity * @sizeOf(model.Row);
        for (d.source.constraints.items) |r| size += r.terms.len * @sizeOf(model.Term);
        return size;
    }

    /// Allocation-free independent exact-rational replay against live `m`.
    /// Checks snapshot identity, model linearity/finiteness, dual sign validity,
    /// every reduced cost `rc_j = c_j - (A^T y)_j`, finite endpoints on every
    /// nonzero reduced cost, exact bound accumulation, sense handling, and tight
    /// outward binary64 rounding.
    pub fn verify(d: *const DualBound, m: *const model.Model) !bool {
        if (!d.matches(m)) return false;
        validateLinearModel(m) catch return false;
        if (d.sense != m.objective_sense) return false;
        const n = m.variables.items.len;
        const m_rows = m.constraints.items.len;
        if (d.y.len != m_rows or d.rc.len != n) return false;
        if (!d.exact_bound.valid() or !d.source_exact_bound.valid()) return false;
        if (!std.math.isFinite(d.lower_bound) or !std.math.isFinite(d.source_bound)) return false;

        var bound = try R.fromF64(m.objective_offset);
        for (m.constraints.items, d.y) |row, y_r| {
            if (!y_r.valid()) return false;
            if (y_r.num > 0) {
                if (!std.math.isFinite(row.lower)) return false;
                bound = try bound.add(try y_r.mul(try R.fromF64(row.lower)));
            } else if (y_r.num < 0) {
                if (!std.math.isFinite(row.upper)) return false;
                bound = try bound.add(try y_r.mul(try R.fromF64(row.upper)));
            }
        }
        for (m.variables.items, d.rc, 0..) |v, rc_j, j| {
            if (!rc_j.valid()) return false;
            var expected = try R.fromF64(v.cost);
            for (m.constraints.items, d.y) |row, y_r| if (!y_r.isZero()) {
                for (row.terms) |t| if (t.variable == j) {
                    expected = try expected.sub(try y_r.mul(try R.fromF64(t.coefficient)));
                };
            };
            if (!try expected.eql(rc_j)) return false;
            if (rc_j.num > 0) {
                if (!std.math.isFinite(v.lower)) return false;
                bound = try bound.add(try rc_j.mul(try R.fromF64(v.lower)));
            } else if (rc_j.num < 0) {
                if (!std.math.isFinite(v.upper)) return false;
                bound = try bound.add(try rc_j.mul(try R.fromF64(v.upper)));
            }
        }
        if (!try bound.eql(d.exact_bound)) return false;
        const norm_bounds = try bound.bounds();
        if (d.lower_bound != norm_bounds.lower) return false;
        const expected_source_exact = if (d.sense == .maximize) try bound.neg() else bound;
        if (!try expected_source_exact.eql(d.source_exact_bound)) return false;
        const src_bounds = try expected_source_exact.bounds();
        const expected_source_bound = if (d.sense == .maximize) src_bounds.upper else src_bounds.lower;
        if (d.source_bound != expected_source_bound) return false;
        return true;
    }
};

pub const FarkasKind = enum {
    /// Source-coordinate linear combination contradiction:
    /// y_r > 0 charges row upper U_r; y_r < 0 charges row lower L_r;
    /// a = y^T A with a_j > 0 charging v.lower l_j and a_j < 0 charging v.upper u_j;
    /// contradiction = y^T b_eff - sum_j (l_j*max(a_j,0) + u_j*min(a_j,0)) < 0.
    linear,
    /// Direct inconsistent variable bounds: finite l_j > u_j (contradiction = u_j - l_j < 0).
    variable_bound,
    /// Direct inconsistent constraint bounds: finite L_r > U_r (contradiction = U_r - L_r < 0).
    constraint_bound,
};

/// Certified exact-rational Farkas infeasibility proof for a linear Model.
pub const FarkasCertificate = struct {
    allocator: Allocator,
    source: model.Model,
    kind: FarkasKind,
    bound_index: usize = 0,
    y: []R,
    combined: []R,
    contradiction: R,
    contradiction_upper: f64,
    reduced_dimension: usize = 0,

    pub fn deinit(f: *FarkasCertificate) void {
        f.source.deinit();
        f.allocator.free(f.y);
        f.allocator.free(f.combined);
        f.* = undefined;
    }

    pub fn matches(f: *const FarkasCertificate, m: *const model.Model) bool {
        return sameModel(&f.source, m);
    }

    pub fn payload(f: *const FarkasCertificate) usize {
        var size = (f.y.len + f.combined.len) * @sizeOf(R);
        size += f.source.variables.capacity * @sizeOf(model.Variable) + f.source.constraints.capacity * @sizeOf(model.Row);
        for (f.source.constraints.items) |r| size += r.terms.len * @sizeOf(model.Term);
        return size;
    }

    /// Allocation-free independent exact-rational replay against live `m`.
    pub fn verify(f: *const FarkasCertificate, m: *const model.Model) !bool {
        if (!f.matches(m)) return false;
        validateLinearModel(m) catch return false;
        const n = m.variables.items.len;
        const m_rows = m.constraints.items.len;
        if (f.y.len != m_rows or f.combined.len != n) return false;
        if (!f.contradiction.valid() or f.contradiction.num >= 0) return false;
        if (!std.math.isFinite(f.contradiction_upper) or f.contradiction_upper >= 0) return false;

        switch (f.kind) {
            .variable_bound => {
                if (f.bound_index >= n) return false;
                for (f.y) |v| if (!v.valid() or !v.isZero()) return false;
                for (f.combined) |v| if (!v.valid() or !v.isZero()) return false;
                const v = m.variables.items[f.bound_index];
                if (!std.math.isFinite(v.lower) or !std.math.isFinite(v.upper)) return false;
                const diff = try (try R.fromF64(v.upper)).sub(try R.fromF64(v.lower));
                if (diff.num >= 0 or !try diff.eql(f.contradiction)) return false;
                if (f.contradiction_upper != (try diff.bounds()).upper) return false;
                return true;
            },
            .constraint_bound => {
                if (f.bound_index >= m_rows) return false;
                for (f.y) |v| if (!v.valid() or !v.isZero()) return false;
                for (f.combined) |v| if (!v.valid() or !v.isZero()) return false;
                const row = m.constraints.items[f.bound_index];
                if (!std.math.isFinite(row.lower) or !std.math.isFinite(row.upper)) return false;
                const diff = try (try R.fromF64(row.upper)).sub(try R.fromF64(row.lower));
                if (diff.num >= 0 or !try diff.eql(f.contradiction)) return false;
                if (f.contradiction_upper != (try diff.bounds()).upper) return false;
                return true;
            },
            .linear => {
                if (f.bound_index != 0) return false;
                var rhs = R.zero;
                for (m.constraints.items, f.y) |row, y_r| {
                    if (!y_r.valid()) return false;
                    if (y_r.num > 0) {
                        if (!std.math.isFinite(row.upper)) return false;
                        rhs = try rhs.add(try y_r.mul(try R.fromF64(row.upper)));
                    } else if (y_r.num < 0) {
                        if (!std.math.isFinite(row.lower)) return false;
                        rhs = try rhs.add(try y_r.mul(try R.fromF64(row.lower)));
                    }
                }
                for (m.variables.items, f.combined, 0..) |v, a_j, j| {
                    if (!a_j.valid()) return false;
                    var expected = R.zero;
                    for (m.constraints.items, f.y) |row, y_r| if (!y_r.isZero()) {
                        for (row.terms) |t| if (t.variable == j) {
                            expected = try expected.add(try y_r.mul(try R.fromF64(t.coefficient)));
                        };
                    };
                    if (!try expected.eql(a_j)) return false;
                    if (a_j.num > 0) {
                        if (!std.math.isFinite(v.lower)) return false;
                        rhs = try rhs.sub(try a_j.mul(try R.fromF64(v.lower)));
                    } else if (a_j.num < 0) {
                        if (!std.math.isFinite(v.upper)) return false;
                        rhs = try rhs.sub(try a_j.mul(try R.fromF64(v.upper)));
                    }
                }
                if (rhs.num >= 0 or !try rhs.eql(f.contradiction)) return false;
                if (f.contradiction_upper != (try rhs.bounds()).upper) return false;
                return true;
            },
        }
    }
};

/// Exact sparse CSR canonical representation built directly from a source Model,
/// matching model.Canonical's exact column/row ordering without trusting float
/// canonical shifts.
const ExactCanonical = struct {
    allocator: Allocator,
    n: usize,
    m: usize,
    ptr: []usize,
    index: []usize,
    value: []R,
    b: []R,
    c: []R,
    first: []usize,
    second: []?usize,
    sign: []i8,
    row_source: []i64,
    row_sign: []i8,
    row_variable: []?usize,

    fn deinit(e: *ExactCanonical) void {
        const g = e.allocator;
        g.free(e.ptr);
        g.free(e.index);
        g.free(e.value);
        g.free(e.b);
        g.free(e.c);
        g.free(e.first);
        g.free(e.second);
        g.free(e.sign);
        g.free(e.row_source);
        g.free(e.row_sign);
        g.free(e.row_variable);
        e.* = undefined;
    }

    fn problem(e: *const ExactCanonical) rb.Problem {
        return .{
            .a = .{
                .rows = e.m,
                .cols = e.n,
                .csr = .{ .ptr = e.ptr, .index = e.index, .value = e.value },
            },
            .b = e.b,
        };
    }

    fn matchesModelCanonical(e: *const ExactCanonical, c: model.Canonical) bool {
        const nv = e.first.len;
        if (c.n != e.n or c.m != e.m) return false;
        if (c.first.len != nv or c.second.len != nv or c.sign.len != nv or c.shift.len != nv) return false;
        if (c.row_source.len != e.m or c.row_sign.len != e.m or c.row_variable.len != e.m) return false;
        if (e.n != 0 and e.m > std.math.maxInt(usize) / e.n) return false;
        if (c.a.len != e.m * e.n or c.b.len != e.m or c.c.len != e.n) return false;
        for (0..nv) |j| {
            if (c.first[j] != e.first[j] or c.second[j] != e.second[j] or c.sign[j] != @as(f64, @floatFromInt(e.sign[j]))) return false;
        }
        for (0..e.m) |i| {
            if (c.row_source[i] != e.row_source[i] or c.row_sign[i] != @as(f64, @floatFromInt(e.row_sign[i])) or c.row_variable[i] != e.row_variable[i]) return false;
        }
        return true;
    }

    const RowEntry = struct { col: usize, val: R };

    fn init(g: Allocator, source: *const model.Model, compute_rhs: bool) !ExactCanonical {
        try validateLinearModel(source);
        const vars = source.variables.items;
        const nv = vars.len;
        const first = try g.alloc(usize, nv);
        errdefer g.free(first);
        const second = try g.alloc(?usize, nv);
        errdefer g.free(second);
        const sign = try g.alloc(i8, nv);
        errdefer g.free(sign);
        const shifts = try g.alloc(R, nv);
        defer g.free(shifts);

        var n: usize = 0;
        var m: usize = 0;
        for (vars, 0..) |v, j| {
            first[j] = n;
            if (n == std.math.maxInt(usize)) return error.DimensionOverflow;
            n += 1;
            second[j] = null;
            if (std.math.isFinite(v.lower)) {
                shifts[j] = if (compute_rhs) try R.fromF64(v.lower) else R.zero;
                sign[j] = 1;
                if (std.math.isFinite(v.upper)) {
                    if (m == std.math.maxInt(usize)) return error.DimensionOverflow;
                    m += 1;
                }
            } else if (std.math.isFinite(v.upper)) {
                shifts[j] = if (compute_rhs) try R.fromF64(v.upper) else R.zero;
                sign[j] = -1;
            } else {
                shifts[j] = R.zero;
                sign[j] = 1;
                second[j] = n;
                if (n == std.math.maxInt(usize)) return error.DimensionOverflow;
                n += 1;
            }
        }
        for (source.constraints.items) |r| {
            if (std.math.isFinite(r.upper)) {
                if (m == std.math.maxInt(usize)) return error.DimensionOverflow;
                m += 1;
            }
            if (std.math.isFinite(r.lower)) {
                if (m == std.math.maxInt(usize)) return error.DimensionOverflow;
                m += 1;
            }
        }
        if (m == std.math.maxInt(usize) or n > std.math.maxInt(usize) - m) return error.DimensionOverflow;

        const c = try g.alloc(R, n);
        errdefer g.free(c);
        @memset(c, R.zero);
        for (vars, 0..) |v, j| {
            const cost = try R.fromF64(v.cost);
            c[first[j]] = if (sign[j] < 0) try cost.neg() else cost;
            if (second[j]) |k| c[k] = try cost.neg();
        }

        const b = try g.alloc(R, m);
        errdefer g.free(b);
        @memset(b, R.zero);
        const row_source = try g.alloc(i64, m);
        errdefer g.free(row_source);
        const row_sign = try g.alloc(i8, m);
        errdefer g.free(row_sign);
        const row_variable = try g.alloc(?usize, m);
        errdefer g.free(row_variable);
        @memset(row_variable, null);
        const ptr = try g.alloc(usize, m + 1);
        errdefer g.free(ptr);
        ptr[0] = 0;

        var idx_list: std.ArrayList(usize) = .empty;
        errdefer idx_list.deinit(g);
        var val_list: std.ArrayList(R) = .empty;
        errdefer val_list.deinit(g);
        var scratch: std.ArrayList(RowEntry) = .empty;
        defer scratch.deinit(g);

        var row_i: usize = 0;
        for (source.constraints.items, 0..) |r, src_idx| {
            const bounds = [_]f64{ r.upper, r.lower };
            const signs = [_]i8{ 1, -1 };
            for (bounds, signs) |bound, s| if (std.math.isFinite(bound)) {
                scratch.clearRetainingCapacity();
                var rhs = if (compute_rhs) try R.fromF64(bound) else R.zero;
                for (r.terms) |t| {
                    const coeff = try R.fromF64(t.coefficient);
                    if (compute_rhs and !shifts[t.variable].isZero()) {
                        rhs = try rhs.sub(try coeff.mul(shifts[t.variable]));
                    }
                    const s_coeff = if (s < 0) try coeff.neg() else coeff;
                    const first_val = if (sign[t.variable] < 0) try s_coeff.neg() else s_coeff;
                    try scratch.append(g, .{ .col = first[t.variable], .val = first_val });
                    if (second[t.variable]) |k| {
                        try scratch.append(g, .{ .col = k, .val = try s_coeff.neg() });
                    }
                }
                std.mem.sort(RowEntry, scratch.items, {}, struct {
                    fn less(_: void, lhs: RowEntry, rhs_e: RowEntry) bool {
                        return lhs.col < rhs_e.col;
                    }
                }.less);
                var pos: usize = 0;
                while (pos < scratch.items.len) {
                    const col = scratch.items[pos].col;
                    var sum = R.zero;
                    while (pos < scratch.items.len and scratch.items[pos].col == col) : (pos += 1) {
                        sum = try sum.add(scratch.items[pos].val);
                    }
                    if (!sum.isZero()) {
                        try idx_list.append(g, col);
                        try val_list.append(g, sum);
                    }
                }
                if (compute_rhs) b[row_i] = if (s < 0) try rhs.neg() else rhs;
                row_source[row_i] = @intCast(src_idx);
                row_sign[row_i] = s;
                row_i += 1;
                ptr[row_i] = idx_list.items.len;
            };
        }
        for (vars, 0..) |v, j| if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper)) {
            try idx_list.append(g, first[j]);
            try val_list.append(g, R.one);
            if (compute_rhs) b[row_i] = try (try R.fromF64(v.upper)).sub(shifts[j]);
            row_source[row_i] = -1;
            row_sign[row_i] = 1;
            row_variable[row_i] = j;
            row_i += 1;
            ptr[row_i] = idx_list.items.len;
        };

        const index = try idx_list.toOwnedSlice(g);
        errdefer g.free(index);
        const value = try val_list.toOwnedSlice(g);
        errdefer g.free(value);

        const result = ExactCanonical{
            .allocator = g,
            .n = n,
            .m = m,
            .ptr = ptr,
            .index = index,
            .value = value,
            .b = b,
            .c = c,
            .first = first,
            .second = second,
            .sign = sign,
            .row_source = row_source,
            .row_sign = row_sign,
            .row_variable = row_variable,
        };
        try result.problem().validate();
        return result;
    }
};

const ReducedSolve = struct {
    allocator: Allocator,
    values: []R,
    reduced_dimension: usize,

    fn deinit(s: *ReducedSolve) void {
        s.allocator.free(s.values);
        s.* = undefined;
    }
};

/// Solves the reduced structural transpose system B_S^T lambda_S = rhs_S of size
/// r x (r + 1), where S is the set of rows whose slack is nonbasic and r is the
/// count of basic structural columns. Never allocates an m x m basis matrix.
/// If `slack_row` is provided, sets lambda[slack_row] = 1 and uses
/// rhs_S[eq] = -A[slack_row, id]; otherwise uses rhs_S[eq] = c[id].
fn solveReducedTranspose(
    g: Allocator,
    problem: rb.Problem,
    basis: []const usize,
    c: ?[]const R,
    slack_row: ?usize,
    max_structural: usize,
) !ReducedSolve {
    try problem.validate();
    const m = problem.a.rows;
    const n = problem.a.cols;
    if (basis.len != m) return error.InvalidBasis;
    if (c) |costs| {
        if (costs.len != n) return error.DimensionMismatch;
        for (costs) |v| if (!v.valid()) return error.InvalidRational;
    }
    const missing = std.math.maxInt(usize);
    const inverse = try g.alloc(usize, n + m);
    defer g.free(inverse);
    @memset(inverse, missing);

    var dimension: usize = 0;
    for (basis, 0..) |id, slot| {
        if (id >= n + m or inverse[id] != missing) return error.InvalidBasis;
        inverse[id] = slot;
        if (id < n) dimension += 1;
    }
    if (slack_row) |k| {
        if (k >= m) return error.InvalidTarget;
        if (inverse[n + k] == missing) return error.TargetNotBasic;
    }
    if (dimension > max_structural) return error.DimensionLimit;
    if (dimension == std.math.maxInt(usize) or (dimension > 0 and dimension > std.math.maxInt(usize) / (dimension + 1) / @sizeOf(R))) {
        return error.DimensionOverflow;
    }

    const support = try g.alloc(usize, dimension);
    defer g.free(support);
    var count: usize = 0;
    for (0..m) |i| if (inverse[n + i] == missing) {
        if (count >= dimension) return error.InvalidBasis;
        support[count] = i;
        count += 1;
    };
    if (count != dimension) return error.InvalidBasis;

    const out = try g.alloc(R, m);
    errdefer g.free(out);
    @memset(out, R.zero);
    if (slack_row) |k| out[k] = R.one;

    if (dimension == 0) {
        return .{ .allocator = g, .values = out, .reduced_dimension = 0 };
    }

    const width = dimension + 1;
    const tableau = try g.alloc(R, dimension * width);
    defer g.free(tableau);

    var eq: usize = 0;
    for (basis) |id| if (id < n) {
        for (support, 0..) |i, j| tableau[eq * width + j] = problem.a.get(i, id);
        tableau[eq * width + dimension] = if (slack_row) |k|
            try problem.a.get(k, id).neg()
        else
            c.?[id];
        eq += 1;
    };

    for (0..dimension) |k| {
        var pivot: ?usize = null;
        for (k..dimension) |i| if (!tableau[i * width + k].isZero()) {
            pivot = i;
            break;
        };
        const row = pivot orelse return error.SingularBasis;
        for (0..width) |j| std.mem.swap(R, &tableau[k * width + j], &tableau[row * width + j]);
        const divisor = tableau[k * width + k];
        for (k + 1..width) |j| tableau[k * width + j] = try tableau[k * width + j].div(divisor);
        tableau[k * width + k] = R.one;
        for (0..dimension) |i| if (i != k) {
            const factor = tableau[i * width + k];
            if (factor.isZero()) continue;
            for (k + 1..width) |j| {
                tableau[i * width + j] = try tableau[i * width + j].sub(try factor.mul(tableau[k * width + j]));
            }
            tableau[i * width + k] = R.zero;
        };
    }

    for (support, 0..) |i, j| out[i] = tableau[j * width + dimension];

    // Independent exact replay of the solved equations B_S^T out = rhs.
    for (basis) |id| if (id < n) {
        var lhs = if (slack_row) |k| problem.a.get(k, id) else R.zero;
        for (support) |i| if (!out[i].isZero()) {
            lhs = try lhs.add(try problem.a.get(i, id).mul(out[i]));
        };
        const expected = if (slack_row != null) R.zero else c.?[id];
        if (!try lhs.eql(expected)) return error.InvalidRecovery;
    };

    return .{ .allocator = g, .values = out, .reduced_dimension = dimension };
}

/// Transfers ownership of `source.*` into the returned DualBound on SUCCESS
/// only; on error, `source.*` remains untouched and owned by the caller.
fn buildDualBound(
    g: Allocator,
    source: *model.Model,
    y_in: []const R,
    reduced_dimension: usize,
    stats: ?*Stats,
) !DualBound {
    try validateLinearModel(source);

    const n = source.variables.items.len;
    const m_rows = source.constraints.items.len;
    if (y_in.len != m_rows) return error.DimensionMismatch;

    var moved = false;
    const y = try g.alloc(R, m_rows);
    errdefer if (!moved) g.free(y);
    const rc = try g.alloc(R, n);
    errdefer if (!moved) g.free(rc);

    var bound = try R.fromF64(source.objective_offset);
    for (source.constraints.items, y_in, y) |row, raw, *dst| {
        if (!raw.valid()) return error.InvalidRational;
        const val = try R.init(raw.num, raw.den);
        dst.* = val;
        noteRational(stats, val);
        if (val.num > 0) {
            if (!std.math.isFinite(row.lower)) return error.InvalidDualSign;
            bound = try bound.add(try val.mul(try R.fromF64(row.lower)));
        } else if (val.num < 0) {
            if (!std.math.isFinite(row.upper)) return error.InvalidDualSign;
            bound = try bound.add(try val.mul(try R.fromF64(row.upper)));
        }
    }

    for (rc, source.variables.items) |*dst, v| {
        dst.* = try R.fromF64(v.cost);
    }
    for (source.constraints.items, y) |row, y_r| if (!y_r.isZero()) {
        for (row.terms) |t| {
            rc[t.variable] = try rc[t.variable].sub(try y_r.mul(try R.fromF64(t.coefficient)));
        }
    };

    for (rc, source.variables.items) |rc_j, v| {
        noteRational(stats, rc_j);
        if (rc_j.num > 0) {
            if (!std.math.isFinite(v.lower)) return error.UnboundedReducedCost;
            bound = try bound.add(try rc_j.mul(try R.fromF64(v.lower)));
        } else if (rc_j.num < 0) {
            if (!std.math.isFinite(v.upper)) return error.UnboundedReducedCost;
            bound = try bound.add(try rc_j.mul(try R.fromF64(v.upper)));
        }
    }

    noteRational(stats, bound);
    const norm_bounds = try bound.bounds();
    const sense = source.objective_sense;
    const source_exact = if (sense == .maximize) try bound.neg() else bound;
    const src_bounds = try source_exact.bounds();
    const source_bound = if (sense == .maximize) src_bounds.upper else src_bounds.lower;

    var result = DualBound{
        .allocator = g,
        .source = source.*,
        .sense = sense,
        .y = y,
        .rc = rc,
        .exact_bound = bound,
        .lower_bound = norm_bounds.lower,
        .source_exact_bound = source_exact,
        .source_bound = source_bound,
        .reduced_dimension = reduced_dimension,
    };
    if (!try result.verify(source)) return error.InvalidCertificate;
    source.* = model.Model.init(g);
    moved = true;
    return result;
}

/// Transfers ownership of `source.*` into the returned FarkasCertificate on
/// SUCCESS only; on error, `source.*` remains untouched and owned by caller.
fn buildLinearFarkas(
    g: Allocator,
    source: *model.Model,
    y_in: []const R,
    reduced_dimension: usize,
    stats: ?*Stats,
) !FarkasCertificate {
    try validateLinearModel(source);

    const n = source.variables.items.len;
    const m_rows = source.constraints.items.len;
    if (y_in.len != m_rows) return error.DimensionMismatch;

    var moved = false;
    const y = try g.alloc(R, m_rows);
    errdefer if (!moved) g.free(y);
    const combined = try g.alloc(R, n);
    errdefer if (!moved) g.free(combined);
    @memset(combined, R.zero);

    var rhs = R.zero;
    for (source.constraints.items, y_in, y) |row, raw, *dst| {
        if (!raw.valid()) return error.InvalidRational;
        const val = try R.init(raw.num, raw.den);
        dst.* = val;
        noteRational(stats, val);
        if (val.num > 0) {
            if (!std.math.isFinite(row.upper)) return error.InvalidDualSign;
            rhs = try rhs.add(try val.mul(try R.fromF64(row.upper)));
        } else if (val.num < 0) {
            if (!std.math.isFinite(row.lower)) return error.InvalidDualSign;
            rhs = try rhs.add(try val.mul(try R.fromF64(row.lower)));
        }
        if (!val.isZero()) {
            for (row.terms) |t| {
                combined[t.variable] = try combined[t.variable].add(try val.mul(try R.fromF64(t.coefficient)));
            }
        }
    }

    for (combined, source.variables.items) |a_j, v| {
        noteRational(stats, a_j);
        if (a_j.num > 0) {
            if (!std.math.isFinite(v.lower)) return error.UnboundedFarkas;
            rhs = try rhs.sub(try a_j.mul(try R.fromF64(v.lower)));
        } else if (a_j.num < 0) {
            if (!std.math.isFinite(v.upper)) return error.UnboundedFarkas;
            rhs = try rhs.sub(try a_j.mul(try R.fromF64(v.upper)));
        }
    }

    noteRational(stats, rhs);
    if (rhs.num >= 0) return error.NoContradiction;
    const enc = try rhs.bounds();

    var result = FarkasCertificate{
        .allocator = g,
        .source = source.*,
        .kind = .linear,
        .bound_index = 0,
        .y = y,
        .combined = combined,
        .contradiction = rhs,
        .contradiction_upper = enc.upper,
        .reduced_dimension = reduced_dimension,
    };
    if (!try result.verify(source)) return error.InvalidCertificate;
    source.* = model.Model.init(g);
    moved = true;
    return result;
}

/// Transfers ownership of `source.*` on non-null return only.
fn findBoundInfeasibility(
    g: Allocator,
    source: *model.Model,
    stats: ?*Stats,
) !?FarkasCertificate {
    try validateLinearModel(source);
    const n = source.variables.items.len;
    const m_rows = source.constraints.items.len;

    for (source.variables.items, 0..) |v, j| {
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower > v.upper) {
            const diff = try (try R.fromF64(v.upper)).sub(try R.fromF64(v.lower));
            if (diff.num >= 0) continue;
            noteRational(stats, diff);
            const enc = try diff.bounds();
            var moved = false;
            const y = try g.alloc(R, m_rows);
            errdefer if (!moved) g.free(y);
            @memset(y, R.zero);
            const combined = try g.alloc(R, n);
            errdefer if (!moved) g.free(combined);
            @memset(combined, R.zero);
            var cert = FarkasCertificate{
                .allocator = g,
                .source = source.*,
                .kind = .variable_bound,
                .bound_index = j,
                .y = y,
                .combined = combined,
                .contradiction = diff,
                .contradiction_upper = enc.upper,
            };
            if (!try cert.verify(source)) return error.InvalidCertificate;
            source.* = model.Model.init(g);
            moved = true;
            return cert;
        }
    }
    for (source.constraints.items, 0..) |row, r| {
        if (std.math.isFinite(row.lower) and std.math.isFinite(row.upper) and row.lower > row.upper) {
            const diff = try (try R.fromF64(row.upper)).sub(try R.fromF64(row.lower));
            if (diff.num >= 0) continue;
            noteRational(stats, diff);
            const enc = try diff.bounds();
            var moved = false;
            const y = try g.alloc(R, m_rows);
            errdefer if (!moved) g.free(y);
            @memset(y, R.zero);
            const combined = try g.alloc(R, n);
            errdefer if (!moved) g.free(combined);
            @memset(combined, R.zero);
            var cert = FarkasCertificate{
                .allocator = g,
                .source = source.*,
                .kind = .constraint_bound,
                .bound_index = r,
                .y = y,
                .combined = combined,
                .contradiction = diff,
                .contradiction_upper = enc.upper,
            };
            if (!try cert.verify(source)) return error.InvalidCertificate;
            source.* = model.Model.init(g);
            moved = true;
            return cert;
        }
    }
    return null;
}

fn mapCanonicalToSource(g: Allocator, m_src: usize, row_source: []const i64, row_sign: []const i8, y_can: []const R) ![]R {
    const y_src = try g.alloc(R, m_src);
    errdefer g.free(y_src);
    @memset(y_src, R.zero);
    for (row_source, row_sign, y_can) |src_row, s, val| {
        if (src_row < 0 or val.isZero()) continue;
        const r: usize = @intCast(src_row);
        if (r >= m_src) return error.InvalidBasis;
        const signed = if (s < 0) try val.neg() else val;
        y_src[r] = try y_src[r].add(signed);
    }
    return y_src;
}

fn clampInvalidDualSigns(source: *const model.Model, y_src: []R) void {
    for (source.constraints.items, y_src) |row, *val| {
        if ((val.num > 0 and !std.math.isFinite(row.lower)) or (val.num < 0 and !std.math.isFinite(row.upper))) {
            val.* = R.zero;
        }
    }
}

/// Certify an exact LP dual lower bound from a caller-supplied source-coordinate
/// rational dual vector `y` (length `m.constraints.items.len`). Strictly fails
/// closed on invalid dual signs, unbounded nonzero reduced costs, non-linear or
/// non-finite models, i128 overflow, or source drift during clock callbacks.
pub fn certifyDual(
    g: Allocator,
    m: *const model.Model,
    y: []const R,
    options: Options,
    stats: ?*Stats,
) !DualBound {
    if (stats) |s| s.dual_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    var result = buildDualBound(g, &source, y, 0, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.dual_certified += 1;
        s.dual_from_candidate += 1;
    }
    return result;
}

/// Certify an exact LP dual lower bound from exact represented binary64 dual
/// candidates `y_f64`. Fails closed on NaN/Inf or unrepresentable dyadics.
pub fn certifyDualF64(
    g: Allocator,
    m: *const model.Model,
    y_f64: []const f64,
    options: Options,
    stats: ?*Stats,
) !DualBound {
    if (stats) |s| s.dual_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    const y = g.alloc(R, y_f64.len) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(y);
    for (y, y_f64) |*dst, v| {
        dst.* = R.fromF64(v) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
    }

    var result = buildDualBound(g, &source, y, 0, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.dual_certified += 1;
        s.dual_from_candidate += 1;
    }
    return result;
}

/// Certify an exact LP dual lower bound from a canonical LP basis `basis`
/// (column IDs in `0 .. n_can + m_can - 1`). Solves the reduced structural dual
/// system B_S^T y_S = c_{B_S} in checked i128 arithmetic and verifies directly
/// against the live source Model (strict sign checks, no clamping).
pub fn certifyBasis(
    g: Allocator,
    m: *const model.Model,
    basis: []const usize,
    options: Options,
    stats: ?*Stats,
) !DualBound {
    if (stats) |s| s.dual_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    var canonical = ExactCanonical.init(g, &source, false) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer canonical.deinit();

    var solved = solveReducedTranspose(g, canonical.problem(), basis, canonical.c, null, options.max_structural) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer solved.deinit();
    if (stats) |s| s.max_structural = @max(s.max_structural, solved.reduced_dimension);

    const y_src = mapCanonicalToSource(g, source.constraints.items.len, canonical.row_source, canonical.row_sign, solved.values) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer g.free(y_src);

    var result = buildDualBound(g, &source, y_src, solved.reduced_dimension, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.dual_certified += 1;
        s.dual_from_basis += 1;
    }
    return result;
}

/// Certify an exact LP dual lower bound from a solved `model.LpSolution`.
/// First recovers exact rational duals from `lp.proof.basis` via the reduced
/// structural transpose system (eliminating floating-point dual error on
/// non-dyadic optimal duals and unbounded variables); if basis recovery fails
/// closed (e.g. dimension limit, singularity, or overflow), falls back to the
/// exact represented binary64 `lp.y` vector. Stale contexts or tampered basis
/// signatures fail closed immediately.
pub fn certifyLp(
    g: Allocator,
    m: *const model.Model,
    lp: *const model.LpSolution,
    options: Options,
    stats: ?*Stats,
) !DualBound {
    if (stats) |s| s.dual_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    validateLinearModel(&source) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    if (lp.status != .optimal or lp.proof.status != .optimal) {
        failWithClock(stats, options, start, error.UnsupportedStatus);
        return error.UnsupportedStatus;
    }
    if (!sameModel(&source, &lp.source)) {
        failWithClock(stats, options, start, error.StaleContext);
        return error.StaleContext;
    }
    if (lp.y.len != source.constraints.items.len) {
        failWithClock(stats, options, start, error.DimensionMismatch);
        return error.DimensionMismatch;
    }

    var from_basis = false;
    var best_err: anyerror = error.InvalidBasis;
    var certified: ?DualBound = null;
    errdefer if (certified) |*c| c.deinit();

    if (lp.proof.basis) |b| {
        var canonical = ExactCanonical.init(g, &source, false) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
        defer canonical.deinit();

        if (!canonical.matchesModelCanonical(lp.canonical) or
            b.n != lp.canonical.n or b.m != lp.canonical.m or
            b.basic.len != b.m or b.signature != simplex.signature(lp.canonical.problem()))
        {
            failWithClock(stats, options, start, error.StaleBasis);
            return error.StaleBasis;
        }
        const ids = g.alloc(usize, b.m) catch |err| {
            recordElapsed(stats, options, start);
            return err;
        };
        defer g.free(ids);
        var basis_ok = true;
        for (ids, b.basic, 0..) |*dst, raw, i| {
            if (raw < 0 or raw >= b.n + b.m) {
                basis_ok = false;
                break;
            }
            dst.* = @intCast(raw);
            for (ids[0..i]) |prev| if (prev == dst.*) {
                basis_ok = false;
                break;
            };
            if (!basis_ok) break;
        }
        if (basis_ok) {
            if (solveReducedTranspose(g, canonical.problem(), ids, canonical.c, null, options.max_structural)) |*solved_const| {
                var solved = solved_const.*;
                defer solved.deinit();
                if (stats) |s| s.max_structural = @max(s.max_structural, solved.reduced_dimension);
                if (mapCanonicalToSource(g, source.constraints.items.len, canonical.row_source, canonical.row_sign, solved.values)) |y_src| {
                    defer g.free(y_src);
                    // First attempt exact un-clamped basis duals.
                    if (buildDualBound(g, &source, y_src, solved.reduced_dimension, stats)) |res| {
                        certified = res;
                        from_basis = true;
                    } else |err| {
                        if (err == error.OutOfMemory) {
                            recordElapsed(stats, options, start);
                            return err;
                        }
                        best_err = err;
                        // If simplex stopped with a tiny tolerance-violating sign on a
                        // one-sided row, zero only invalid-sign multipliers and retry
                        // strictly (still failing closed on any unbounded reduced cost).
                        if (err == error.InvalidDualSign) {
                            clampInvalidDualSigns(&source, y_src);
                            if (buildDualBound(g, &source, y_src, solved.reduced_dimension, stats)) |res2| {
                                certified = res2;
                                from_basis = true;
                            } else |err2| {
                                if (err2 == error.OutOfMemory) {
                                    recordElapsed(stats, options, start);
                                    return err2;
                                }
                                best_err = err2;
                            }
                        }
                    }
                } else |err| {
                    if (err == error.OutOfMemory) {
                        recordElapsed(stats, options, start);
                        return err;
                    }
                    best_err = err;
                }
            } else |err| {
                if (err == error.OutOfMemory) {
                    recordElapsed(stats, options, start);
                    return err;
                }
                best_err = err;
            }
        } else {
            best_err = error.InvalidBasis;
        }
    }

    if (certified == null) {
        // Fallback: exact represented binary64 candidate `lp.y` with invalid signs zeroed.
        const y_cand = g.alloc(R, lp.y.len) catch |err| {
            recordElapsed(stats, options, start);
            return err;
        };
        defer g.free(y_cand);
        var dyadic_ok = true;
        for (y_cand, lp.y) |*dst, v| {
            dst.* = R.fromF64(v) catch |err| {
                best_err = err;
                dyadic_ok = false;
                break;
            };
        }
        if (dyadic_ok) {
            clampInvalidDualSigns(&source, y_cand);
            if (buildDualBound(g, &source, y_cand, 0, stats)) |res| {
                certified = res;
            } else |err| {
                if (err == error.OutOfMemory) {
                    recordElapsed(stats, options, start);
                    return err;
                }
                best_err = err;
            }
        }
    }

    if (certified == null) {
        failWithClock(stats, options, start, best_err);
        return best_err;
    }

    var result = certified.?;
    certified = null;
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.dual_certified += 1;
        if (from_basis) s.dual_from_basis += 1 else s.dual_from_candidate += 1;
    }
    return result;
}

/// Certify a caller-supplied exact rational Farkas vector `y` (length
/// `m.constraints.items.len`) directly against live `m`.
/// Sign convention: `y[r] > 0` charges `r.upper`; `y[r] < 0` charges `r.lower`;
/// `a_j = (y^T A)_j` with `a_j > 0` charging `v.lower` and `a_j < 0` charging
/// `v.upper`; requires strict contradiction `< 0`.
pub fn certifyFarkas(
    g: Allocator,
    m: *const model.Model,
    y: []const R,
    options: Options,
    stats: ?*Stats,
) !FarkasCertificate {
    if (stats) |s| s.farkas_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    var result = buildLinearFarkas(g, &source, y, 0, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.farkas_certified += 1;
        s.farkas_from_candidate += 1;
    }
    return result;
}

/// Certify an exact rational Farkas certificate from represented binary64
/// multipliers `y_f64`.
pub fn certifyFarkasF64(
    g: Allocator,
    m: *const model.Model,
    y_f64: []const f64,
    options: Options,
    stats: ?*Stats,
) !FarkasCertificate {
    if (stats) |s| s.farkas_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    const y = g.alloc(R, y_f64.len) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(y);
    for (y, y_f64) |*dst, v| {
        dst.* = R.fromF64(v) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
    }

    var result = buildLinearFarkas(g, &source, y, 0, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.farkas_certified += 1;
        s.farkas_from_candidate += 1;
    }
    return result;
}

/// Certify direct inconsistent variable bounds (`l_j > u_j`) or constraint
/// bounds (`L_r > U_r`) on `m` without requiring a simplex solve.
pub fn certifyBoundInfeasibility(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !FarkasCertificate {
    if (stats) |s| s.farkas_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    const found = findBoundInfeasibility(g, &source, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    var result = found orelse {
        failWithClock(stats, options, start, error.NoContradiction);
        return error.NoContradiction;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.farkas_certified += 1;
        s.farkas_from_bounds += 1;
    }
    return result;
}

/// Recover an exact rational basis row (`lambda = e_target^T B^-1`, supporting
/// both basic structural columns `< n_can` via `rational_basis.recover` and
/// basic slack columns `>= n_can` via reduced structural elimination) and certify
/// a source-coordinate Farkas infeasibility proof directly against live `m`.
pub fn certifyFarkasFromBasisRow(
    g: Allocator,
    m: *const model.Model,
    basis: []const usize,
    target_column: usize,
    options: Options,
    stats: ?*Stats,
) !FarkasCertificate {
    if (stats) |s| s.farkas_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    var canonical = ExactCanonical.init(g, &source, true) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer canonical.deinit();

    const p = canonical.problem();
    if (target_column >= canonical.n + canonical.m) {
        failWithClock(stats, options, start, error.InvalidTarget);
        return error.InvalidTarget;
    }

    const lambda = g.alloc(R, canonical.m) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(lambda);

    var reduced_dim: usize = 0;
    if (target_column < canonical.n) {
        var row = rb.recover(g, p, basis, target_column, .{ .max_structural = options.max_structural }) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
        defer row.deinit();
        @memcpy(lambda, row.lambda);
        reduced_dim = row.reduced_dimension;
    } else {
        var solved = solveReducedTranspose(g, p, basis, null, target_column - canonical.n, options.max_structural) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
        defer solved.deinit();
        // Verify full projection identity via rational_basis.project.
        var proj = rb.project(g, p, solved.values) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
        defer proj.deinit();
        if (!(proj.verify(p, solved.values) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        })) {
            failWithClock(stats, options, start, error.InvalidRecovery);
            return error.InvalidRecovery;
        }
        @memcpy(lambda, solved.values);
        reduced_dim = solved.reduced_dimension;
    }
    if (stats) |s| s.max_structural = @max(s.max_structural, reduced_dim);

    const y_pos = mapCanonicalToSource(g, source.constraints.items.len, canonical.row_source, canonical.row_sign, lambda) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer g.free(y_pos);

    var result: ?FarkasCertificate = null;
    errdefer if (result) |*c| c.deinit();
    var last_err: anyerror = error.NoContradiction;

    if (buildLinearFarkas(g, &source, y_pos, reduced_dim, stats)) |cert| {
        result = cert;
    } else |err| {
        if (err == error.OutOfMemory) {
            recordElapsed(stats, options, start);
            return err;
        }
        last_err = err;
    }

    if (result == null) {
        const y_neg = g.alloc(R, y_pos.len) catch |err| {
            recordElapsed(stats, options, start);
            return err;
        };
        defer g.free(y_neg);
        for (y_neg, y_pos) |*dst, v| {
            dst.* = v.neg() catch |err| {
                failWithClock(stats, options, start, err);
                return err;
            };
        }
        if (buildLinearFarkas(g, &source, y_neg, reduced_dim, stats)) |cert| {
            result = cert;
        } else |err| {
            if (err == error.OutOfMemory) {
                recordElapsed(stats, options, start);
                return err;
            }
            last_err = err;
        }
    }

    if (result == null) {
        failWithClock(stats, options, start, last_err);
        return last_err;
    }

    var final = result.?;
    result = null;
    errdefer final.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!final.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.farkas_certified += 1;
        s.farkas_from_basis += 1;
    }
    return final;
}

/// Certify an infeasible `model.LpSolution` directly against live `m` using
/// exact rational source bounds or exact rational conversion of `lp.proof.farkas`.
pub fn certifyInfeasibleLp(
    g: Allocator,
    m: *const model.Model,
    lp: *const model.LpSolution,
    options: Options,
    stats: ?*Stats,
) !FarkasCertificate {
    if (stats) |s| s.farkas_attempted += 1;
    try checkClock(options, stats);
    var source = try cloneSnapshot(g, m, stats);
    defer source.deinit();
    const start = stamp(options);
    try checkClock(options, stats);

    validateLinearModel(&source) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    if (lp.status != .infeasible or lp.proof.status != .infeasible) {
        failWithClock(stats, options, start, error.UnsupportedStatus);
        return error.UnsupportedStatus;
    }
    if (!sameModel(&source, &lp.source)) {
        failWithClock(stats, options, start, error.StaleContext);
        return error.StaleContext;
    }

    // 1. Check direct inconsistent variable/constraint bounds first.
    if (findBoundInfeasibility(g, &source, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    }) |*bound_cert_const| {
        var bound_cert = bound_cert_const.*;
        errdefer bound_cert.deinit();
        recordElapsed(stats, options, start);
        try checkClock(options, stats);
        if (!bound_cert.matches(m)) {
            noteFailure(stats, error.SourceMutated);
            return error.SourceMutated;
        }
        if (stats) |s| {
            s.farkas_certified += 1;
            s.farkas_from_bounds += 1;
        }
        return bound_cert;
    }

    // 2. Verify canonical metadata matches source and convert exact binary64 Farkas weights.
    var canonical = ExactCanonical.init(g, &source, false) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer canonical.deinit();
    if (!canonical.matchesModelCanonical(lp.canonical) or lp.proof.farkas.len != canonical.m) {
        failWithClock(stats, options, start, error.DimensionMismatch);
        return error.DimensionMismatch;
    }

    const f_can = g.alloc(R, canonical.m) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(f_can);
    for (f_can, lp.proof.farkas) |*dst, v| {
        const q = R.fromF64(v) catch |err| {
            failWithClock(stats, options, start, err);
            return err;
        };
        if (q.num < 0) {
            failWithClock(stats, options, start, error.InvalidDualSign);
            return error.InvalidDualSign;
        }
        dst.* = q;
    }

    const y_src = mapCanonicalToSource(g, source.constraints.items.len, canonical.row_source, canonical.row_sign, f_can) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    defer g.free(y_src);

    var result = buildLinearFarkas(g, &source, y_src, 0, stats) catch |err| {
        failWithClock(stats, options, start, err);
        return err;
    };
    errdefer result.deinit();

    recordElapsed(stats, options, start);
    try checkClock(options, stats);
    if (!result.matches(m)) {
        noteFailure(stats, error.SourceMutated);
        return error.SourceMutated;
    }
    if (stats) |s| {
        s.farkas_certified += 1;
        s.farkas_from_candidate += 1;
    }
    return result;
}
