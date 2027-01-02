//! Opt-in root GMI proof compiler. No approximate tableau row is treated as exact.
//! Initial domain: the corrective canonicalExact finite-lower one-to-one map.
//! Every slack is conservatively continuous. Stored cuts are primitive integer
//! rows exactly representable in binary64; no epsilon/drop/rounding waiver.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const math = @import("milp_cuts.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const R = rb.Rational;
const Allocator = std.mem.Allocator;
/// Optional timing observer. It must preserve borrowed input lifetimes, allocator
/// identity and Model ownership internals, and may not modify Context/LP storage.
/// Value-level source changes are detected by separate after all observations;
/// source drift discards the entire batch. Concurrent access is not supported.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };
pub const Options = struct { max_structural: usize = 128, clock: ?Clock = null, max_cuts_per_round: usize = 8, max_total_cuts: usize = 64, max_time_ns: ?u64 = null };
pub const Stats = struct {
    rounds: usize = 0,
    node_rounds: usize = 0,
    node_admitted: usize = 0,
    stopped_budget: usize = 0,
    attempted: usize = 0,
    recovered: usize = 0,
    compiled: usize = 0,
    admitted: usize = 0,
    no_violation: usize = 0,
    integer_rhs: usize = 0,
    integer_point: usize = 0,
    rejected_source: usize = 0,
    rejected_basis: usize = 0,
    rejected_domain: usize = 0,
    rejected_float: usize = 0,
    max_structural: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    max_scale_bits: usize = 0,
    peak_payload_bytes: usize = 0,
    context_ns: u64 = 0,
    recovery_ns: u64 = 0,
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
fn bits(n: u128) usize {
    return @intCast(128 - @clz(n));
}
fn note(s: *Stats, q: R) void {
    s.max_num_bits = @max(s.max_num_bits, bits(magnitude(q.num) catch return));
    s.max_den_bits = @max(s.max_den_bits, bits(@intCast(q.den)));
}
fn sameModel(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or a.constraints.items.len != b.constraints.items.len or a.objective_offset != b.objective_offset or a.objective_sense != b.objective_sense or a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or a.cones.items.len != 0 or b.cones.items.len != 0) return false;
    for (a.variables.items, b.variables.items) |x, y| if (x.lower != y.lower or x.upper != y.upper or x.cost != y.cost or x.kind != y.kind) return false;
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (x.lower != y.lower or x.upper != y.upper or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
    }
    return true;
}
pub const Context = struct {
    allocator: Allocator,
    source: model.Model,
    exact: rb.OwnedProblem,
    basis: []usize,
    shifts: []R,
    integer: []bool,
    pub fn deinit(c: *Context) void {
        c.source.deinit();
        c.exact.deinit();
        c.allocator.free(c.basis);
        c.allocator.free(c.shifts);
        c.allocator.free(c.integer);
        c.* = undefined;
    }
    pub fn matches(c: *const Context, m: *const model.Model) bool {
        return sameModel(&c.source, m);
    }
    /// Check the exact matrix/RHS against the owned SOURCE, independently of the
    /// floating dictionary. Source rows are coalesced and retain canonical order.
    pub fn verify(c: *const Context) !bool {
        const p = c.exact.problem;
        try p.validate();
        const n = c.source.variables.items.len;
        if (c.source.quadratic.items.len != 0 or c.source.cones.items.len != 0 or p.a.cols != n or c.shifts.len != n or c.integer.len != n or c.basis.len != p.a.rows) return false;
        for (c.source.variables.items, 0..) |v, j| {
            if (!std.math.isFinite(v.lower) or !try c.shifts[j].eql(try R.fromF64(v.lower))) return false;
            const integer = v.kind != .continuous;
            if (c.integer[j] != integer or (integer and c.shifts[j].den != 1)) return false;
        }
        var i: usize = 0;
        for (c.source.constraints.items) |r| {
            for (r.terms, 0..) |t, k| if (t.variable >= n or !std.math.isFinite(t.coefficient) or (k > 0 and t.variable <= r.terms[k - 1].variable)) return false;
            const bounds = [_]f64{ r.upper, r.lower };
            const signs = [_]i128{ 1, -1 };
            for (bounds, signs) |bound, sign| if (std.math.isFinite(bound)) {
                if (i >= p.a.rows) return false;
                var rhs = try (try R.fromF64(bound)).mul(.{ .num = sign });
                var cursor: usize = 0;
                for (0..n) |j| {
                    var expected_coefficient = R.zero;
                    if (cursor < r.terms.len and r.terms[cursor].variable == j) {
                        expected_coefficient = try (try R.fromF64(r.terms[cursor].coefficient)).mul(.{ .num = sign });
                        cursor += 1;
                    }
                    if (!try expected_coefficient.eql(p.a.get(i, j))) return false;
                    rhs = try rhs.sub(try expected_coefficient.mul(c.shifts[j]));
                }
                if (!try rhs.eql(p.b[i])) return false;
                i += 1;
            };
        }
        for (c.source.variables.items, 0..) |v, j| if (std.math.isFinite(v.upper)) {
            if (i >= p.a.rows) return false;
            for (0..n) |k| if (!try p.a.get(i, k).eql(if (k == j) R.one else R.zero)) return false;
            if (!try p.b[i].eql(try (try R.fromF64(v.upper)).sub(c.shifts[j]))) return false;
            i += 1;
        };
        return i == p.a.rows;
    }
    pub fn payload(c: *const Context) usize {
        var size = c.exact.values.len * @sizeOf(R) + c.exact.rhs.len * @sizeOf(R) + c.basis.len * @sizeOf(usize) + c.shifts.len * @sizeOf(R) + c.integer.len * @sizeOf(bool);
        size += c.source.variables.capacity * @sizeOf(model.Variable) + c.source.constraints.capacity * @sizeOf(model.Row);
        for (c.source.constraints.items) |r| size += r.terms.len * @sizeOf(model.Term);
        return size;
    }
};
/// Context must match a successful CURRENT LP snapshot and strict source map.
pub fn context(g: Allocator, m: *const model.Model, lp: *const model.LpSolution) !Context {
    if (lp.status != .optimal or lp.proof.status != .optimal) return error.UnsupportedStatus;
    if (!sameModel(m, &lp.source)) return error.StaleContext;
    if (!math.canonicalExact(m, lp)) return error.UnsupportedCanonical;
    const c = lp.canonical;
    const b = lp.proof.basis orelse return error.InvalidBasis;
    if (b.n != c.n or b.m != c.m or b.basic.len != c.m or b.signature != simplex.signature(c.problem()) or lp.x.len != c.n or lp.proof.x.len != c.n or lp.proof.y.len != c.m) return error.StaleBasis;
    if (b.row_sign.len != 0 and b.row_sign.len != c.m) return error.UnsupportedOrientation;
    for (b.row_sign) |s| if (s != 1 and s != -1) return error.UnsupportedOrientation;
    if (lp.y.len != m.constraints.items.len or lp.rc.len != c.n or lp.proof.rc.len != c.n or !std.math.isFinite(lp.objective) or !std.math.isFinite(lp.proof.objective)) return error.InvalidPoint;
    for ([_][]const f64{ lp.x, lp.y, lp.rc, lp.proof.x, lp.proof.y, lp.proof.rc }) |vector| for (vector) |v| if (!std.math.isFinite(v)) return error.InvalidPoint;
    const ids = try g.alloc(usize, c.m);
    errdefer g.free(ids);
    for (ids, b.basic, 0..) |*id, raw, i| {
        if (raw < 0 or raw >= c.n + c.m) return error.InvalidBasis;
        id.* = @intCast(raw);
        for (ids[0..i]) |previous| if (previous == id.*) return error.InvalidBasis;
    }
    var source = try m.clone(g);
    errdefer source.deinit();
    var exact = try rb.fromF64(g, c.m, c.n, c.a, c.b);
    errdefer exact.deinit();
    const shifts = try g.alloc(R, c.n);
    errdefer g.free(shifts);
    const integer = try g.alloc(bool, c.n);
    errdefer g.free(integer);
    for (shifts, integer, m.variables.items) |*shift, *tag, v| {
        shift.* = try R.fromF64(v.lower);
        tag.* = v.kind != .continuous;
        if (tag.* and shift.den != 1) return error.UnsupportedOrientation;
    }
    var result = Context{ .allocator = g, .source = source, .exact = exact, .basis = ids, .shifts = shifts, .integer = integer };
    if (!try result.verify()) return error.UnprovedSource;
    return result;
}
pub fn fraction(a: R) !R {
    if (!a.valid()) return error.InvalidRational;
    return R.init(@mod(a.num, a.den), a.den);
}
/// Exact normalized GMI coefficients. Slack callers always pass integer=false.
pub fn coefficient(a: R, beta: R, integer: bool) !R {
    const f = try fraction(beta);
    if (f.isZero()) return error.IntegerRhs;
    if (integer) {
        const t = try fraction(a);
        const difference = try t.sub(f);
        return if (difference.num <= 0) t.div(f) else (try R.one.sub(t)).div(try R.one.sub(f));
    }
    return if (a.num >= 0) a.div(f) else (try a.neg()).div(try R.one.sub(f));
}
fn lcm(a: i128, b: i128) !i128 {
    const gcd: i128 = @intCast(std.math.gcd(@as(u128, @intCast(a)), @as(u128, @intCast(b))));
    return std.math.mul(i128, @divExact(a, gcd), b);
}
pub const Proof = struct {
    allocator: Allocator,
    row: rb.Row,
    gamma: []R,
    source_coefficients: []R,
    source_rhs: R,
    scale: R,
    integer_coefficients: []R,
    integer_rhs: R,
    terms: []model.Term,
    lower: f64,
    lcm_bits: usize,
    pub fn deinit(p: *Proof) void {
        p.row.deinit();
        p.allocator.free(p.gamma);
        p.allocator.free(p.source_coefficients);
        p.allocator.free(p.integer_coefficients);
        p.allocator.free(p.terms);
        p.* = undefined;
    }
    pub fn payload(p: *const Proof) usize {
        return p.row.lambda.len * @sizeOf(R) + p.row.projection.coefficients.len * @sizeOf(R) + (p.row.support.len + p.row.basis_inverse.len) * @sizeOf(usize) + (p.gamma.len + p.source_coefficients.len + p.integer_coefficients.len) * @sizeOf(R) + p.terms.len * @sizeOf(model.Term) + p.row.reduced_workspace_bytes;
    }
    /// Verify exact row, integrality tags, split coefficients, slack substitution,
    /// source offset, positive normalization and the ACTUAL stored float bytes.
    pub fn verify(p: *const Proof, c: *const Context, m: *const model.Model) !bool {
        if (!c.matches(m) or !try c.verify() or !try p.row.verify(c.exact.problem, c.basis)) return false;
        const a = c.exact.problem.a;
        const n = a.cols;
        const missing = std.math.maxInt(usize);
        if (p.row.target >= n or !c.integer[p.row.target] or p.gamma.len != n + a.rows or p.source_coefficients.len != n or p.integer_coefficients.len != n or !p.scale.valid() or p.scale.num <= 0) return false;
        for (p.gamma, 0..) |gamma, id| {
            const expected = if (p.row.basis_inverse[id] != missing) R.zero else try coefficient(p.row.projection.coefficients[id], p.row.projection.rhs, id < n and c.integer[id]);
            if (!try gamma.eql(expected) or gamma.num < 0) return false;
        }
        var rhs = R.one;
        for (p.row.support) |i| rhs = try rhs.sub(try p.gamma[n + i].mul(c.exact.problem.b[i]));
        for (0..n) |j| {
            var g_j = p.gamma[j];
            for (p.row.support) |i| {
                const entry = a.get(i, j);
                if (!entry.isZero()) g_j = try g_j.sub(try p.gamma[n + i].mul(entry));
            }
            if (!try g_j.eql(p.source_coefficients[j])) return false;
            rhs = try rhs.add(try g_j.mul(c.shifts[j]));
            if (!try (try g_j.mul(p.scale)).eql(p.integer_coefficients[j]) or p.integer_coefficients[j].den != 1) return false;
        }
        if (!try rhs.eql(p.source_rhs) or !try (try rhs.mul(p.scale)).eql(p.integer_rhs) or p.integer_rhs.den != 1) return false;
        return p.verifyStored(c, p.terms, p.lower);
    }
    pub fn verifyStored(p: *const Proof, c: *const Context, terms: []const model.Term, lower: f64) !bool {
        if (!std.math.isFinite(lower) or !try (try R.fromF64(lower)).eql(p.integer_rhs)) return false;
        var cursor: usize = 0;
        for (p.integer_coefficients, 0..) |q, j| if (!q.isZero()) {
            if (cursor >= terms.len or terms[cursor].variable != j or !std.math.isFinite(terms[cursor].coefficient) or !try (try R.fromF64(terms[cursor].coefficient)).eql(q)) return false;
            cursor += 1;
        };
        if (cursor != terms.len) return false;
        // The actual float source row must shift back EXACTLY, not round into a
        // different LP. This retains the corrective source-equivalence barrier.
        var shifted = cert.Sum{};
        shifted.add(lower, 1);
        for (terms) |t| shifted.add(-t.coefficient, c.source.variables.items[t.variable].lower);
        return shifted.exactValue() != null;
    }
};
/// Takes ownership of row on SUCCESS only. Normalization remains exact; if the
/// primitive integer row cannot be stored/replayed exactly, no cut is returned.
pub fn derive(c: *const Context, row: rb.Row) !Proof {
    if (!try c.verify() or !try row.verify(c.exact.problem, c.basis)) return error.InvalidProof;
    const g = c.allocator;
    const a = c.exact.problem.a;
    const n = a.cols;
    if (row.target >= n or !c.integer[row.target]) return error.NotIntegerTarget;
    if ((try fraction(row.projection.rhs)).isZero()) return error.IntegerRhs;
    const gamma = try g.alloc(R, n + a.rows);
    errdefer g.free(gamma);
    const missing = std.math.maxInt(usize);
    for (gamma, 0..) |*v, id| v.* = if (row.basis_inverse[id] != missing) R.zero else try coefficient(row.projection.coefficients[id], row.projection.rhs, id < n and c.integer[id]);
    const coefficients = try g.alloc(R, n);
    errdefer g.free(coefficients);
    var rhs = R.one;
    for (row.support) |i| rhs = try rhs.sub(try gamma[n + i].mul(c.exact.problem.b[i]));
    for (coefficients, 0..) |*v, j| {
        v.* = gamma[j];
        for (row.support) |i| {
            const entry = a.get(i, j);
            if (!entry.isZero()) v.* = try v.sub(try gamma[n + i].mul(entry));
        }
        rhs = try rhs.add(try v.mul(c.shifts[j]));
    }
    var multiple: i128 = rhs.den;
    for (coefficients) |v| multiple = try lcm(multiple, v.den);
    const integers = try g.alloc(R, n);
    errdefer g.free(integers);
    var integer_rhs = try std.math.mul(i128, rhs.num, @divExact(multiple, rhs.den));
    var divisor = try magnitude(integer_rhs);
    for (integers, coefficients) |*v, q| {
        v.* = try R.init(try std.math.mul(i128, q.num, @divExact(multiple, q.den)), 1);
        // The RHS and any leading coefficients can all be zero. gcd(0, 0)
        // violates std.math.gcd's precondition even for a valid nonzero row.
        const value = try magnitude(v.num);
        if (value != 0) divisor = if (divisor == 0) value else std.math.gcd(divisor, value);
    }
    if (divisor == 0) divisor = 1;
    const common: i128 = @intCast(divisor);
    for (integers) |*v| v.num = @divExact(v.num, common);
    integer_rhs = @divExact(integer_rhs, common);
    const scale = try R.init(multiple, common);
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    for (integers, 0..) |v, j| if (!v.isZero()) {
        const value = try v.toF64Exact();
        if (!try (try R.fromF64(value)).eql(v)) return error.InexactConversion;
        try terms.append(g, .{ .variable = j, .coefficient = value });
    };
    const exact_rhs = try R.init(integer_rhs, 1);
    const lower = try exact_rhs.toF64Exact();
    if (!try (try R.fromF64(lower)).eql(exact_rhs)) return error.InexactConversion;
    const stored = try terms.toOwnedSlice(g);
    errdefer g.free(stored);
    var proof = Proof{ .allocator = g, .row = row, .gamma = gamma, .source_coefficients = coefficients, .source_rhs = rhs, .scale = scale, .integer_coefficients = integers, .integer_rhs = exact_rhs, .terms = stored, .lower = lower, .lcm_bits = bits(@intCast(multiple)) };
    // Exact source bytes alone do not guarantee an exact RE-canonicalization.
    // An unrepresentable shifted RHS is an output-domain skip, not a corrupt
    // proof and never permission to admit a rounded model row.
    var shifted = cert.Sum{};
    shifted.add(lower, 1);
    for (stored) |t| shifted.add(-t.coefficient, c.source.variables.items[t.variable].lower);
    if (shifted.exactValue() == null) return error.InexactConversion;
    if (!try proof.verify(c, &c.source)) return error.InvalidProof;
    return proof;
}
fn checkClock(options: Options, stats: *Stats) !void {
    if (GuardedClock.upstreamMutated(options.clock)) {
        stats.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return error.TimeLimit;
    }
}
pub fn compile(c: *const Context, target: usize, options: Options, stats: *Stats) !Proof {
    try checkClock(options, stats);
    stats.attempted += 1;
    var start = stamp(options);
    try checkClock(options, stats);
    var row = rb.recover(c.allocator, c.exact.problem, c.basis, target, .{ .max_structural = options.max_structural }) catch |err| {
        stats.recovery_ns +|= elapsed(options, start);
        return err;
    };
    var row_owned = true;
    errdefer if (row_owned) row.deinit();
    stats.recovery_ns +|= elapsed(options, start);
    try checkClock(options, stats);
    stats.recovered += 1;
    stats.max_structural = @max(stats.max_structural, row.reduced_dimension);
    for (row.lambda) |v| note(stats, v);
    for (row.projection.coefficients) |v| note(stats, v);
    note(stats, row.projection.rhs);
    start = stamp(options);
    try checkClock(options, stats);
    var proof = derive(c, row) catch |err| {
        stats.derive_ns +|= elapsed(options, start);
        return err;
    };
    row_owned = false;
    errdefer proof.deinit();
    stats.derive_ns +|= elapsed(options, start);
    try checkClock(options, stats);
    stats.compiled += 1;
    stats.max_scale_bits = @max(stats.max_scale_bits, proof.lcm_bits);
    for (proof.gamma) |v| note(stats, v);
    for (proof.source_coefficients) |v| note(stats, v);
    note(stats, proof.source_rhs);
    note(stats, proof.scale);
    stats.peak_payload_bytes = @max(stats.peak_payload_bytes, c.payload() + proof.payload());
    return proof;
}
fn rejected(stats: *Stats, err: anyerror) bool {
    switch (err) {
        error.TimeLimit => {}, // checkClock already recorded the stopped stage.
        error.IntegerRhs => stats.integer_rhs += 1,
        error.InexactConversion, error.UnrepresentableFloat => stats.rejected_float += 1,
        error.Overflow, error.UnrepresentableDyadic, error.DimensionLimit => stats.rejected_domain += 1,
        error.InvalidBasis, error.StaleBasis, error.SingularBasis, error.InvalidTarget, error.TargetNotBasic => stats.rejected_basis += 1,
        error.UnsupportedCanonical, error.UnsupportedOrientation, error.StaleContext, error.UnsupportedStatus, error.NotIntegerTarget, error.InvalidPoint, error.UnprovedSource => stats.rejected_source += 1,
        else => return false,
    }
    return true;
}
/// Batch separator for root or owned subtree node models: batch proofs
/// reference this frozen pre-admission context (so subtree node cuts are valid
/// for that node's subtree bounds only and never mutate sibling subtrees).
/// The caller must invoke again with a fresh LP after rows/bounds change.
/// Admission is atomic: stage owned, verified rows; perform all clock/allocation
/// callbacks; compare the live source to that context; then append without any
/// callback or allocation. OOM or source drift admits none of this batch.
/// Like Model generally, borrowed storage and allocator operations require
/// exclusive ownership; allocator callbacks must not reenter or mutate Model.
pub fn separate(m: *model.Model, lp: *const model.LpSolution, limit: usize, options: Options, stats: *Stats) !usize {
    if (GuardedClock.upstreamMutated(options.clock)) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    const start = stamp(options);
    var c = context(m.allocator, m, lp) catch |err| {
        stats.context_ns +|= elapsed(options, start);
        if (rejected(stats, err)) return 0;
        return err;
    };
    defer c.deinit();
    stats.context_ns +|= elapsed(options, start);
    stats.peak_payload_bytes = @max(stats.peak_payload_bytes, c.payload());
    var pending: std.ArrayList(model.Row) = .empty;
    defer {
        for (pending.items) |r| m.allocator.free(r.terms);
        pending.deinit(m.allocator);
    }
    var pending_bytes: usize = 0;
    for (c.basis) |id| {
        if (pending.items.len >= limit) break;
        if (budgetExceeded(options, start)) {
            stats.stopped_budget += 1;
            break;
        }
        if (id >= c.integer.len or !c.integer[id]) continue;
        // Efficacy selection only: never changes a proved inequality or uses an
        // epsilon. Integer LP points do not need this target split cut.
        if (lp.x[id] == @round(lp.x[id])) {
            stats.integer_point += 1;
            continue;
        }
        var proof = compile(&c, id, options, stats) catch |err| {
            if (rejected(stats, err)) continue;
            return err;
        };
        defer proof.deinit();
        stats.peak_payload_bytes = @max(stats.peak_payload_bytes, c.payload() + proof.payload() + pending_bytes + pending.capacity * @sizeOf(model.Row));
        const verify_start = stamp(options);
        if (!try proof.verify(&c, &c.source)) return error.InvalidProof;
        stats.verify_ns +|= elapsed(options, verify_start);
        var violation = cert.Sum{};
        for (proof.terms) |t| violation.add(t.coefficient, lp.x[t.variable]);
        violation.add(-proof.lower, 1);
        if (!violation.valid or !violation.negative or violation.zero()) {
            stats.no_violation += 1;
            continue;
        }
        // derive/verifyStored already prove unique, sorted, nonzero terms and
        // exact stored bytes. Transfer those owned bytes, never recoalesce them.
        const retained = proof.terms.len * @sizeOf(model.Term);
        try pending.append(m.allocator, .{ .terms = proof.terms, .lower = proof.lower, .upper = model.inf });
        stats.peak_payload_bytes = @max(stats.peak_payload_bytes, c.payload() + proof.payload() + pending_bytes + pending.capacity * @sizeOf(model.Row));
        proof.terms = &.{};
        pending_bytes += retained;
    }
    // Reserve before the last epoch check: committing verified rows below cannot
    // invoke user code (including the timing observer) between check and append.
    try m.constraints.ensureUnusedCapacity(m.allocator, pending.items.len);
    if (GuardedClock.upstreamMutated(options.clock) or !c.matches(m)) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    const admitted = pending.items.len;
    m.constraints.appendSliceAssumeCapacity(pending.items);
    pending.clearRetainingCapacity(); // Model now owns every terms allocation.
    stats.admitted += admitted;
    return admitted;
}
