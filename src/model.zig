const std = @import("std");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const Allocator = std.mem.Allocator;
pub const inf = std.math.inf(f64);
pub const Term = struct { variable: usize, coefficient: f64 };
pub const ObjectiveSense = enum { minimize, maximize };
pub const Kind = enum { continuous, integer, binary };
pub const Variable = struct { lower: f64 = 0, upper: f64 = inf, cost: f64 = 0, kind: Kind = .continuous };
pub const Row = struct { terms: []Term, lower: f64, upper: f64 };
pub const Cone = struct { normal: usize, tangent1: usize, tangent2: usize, mu: f64 = 1 };
fn coalesce(g: Allocator, terms: []const Term, n: usize) ![]Term {
    var copy = try g.dupe(Term, terms);
    errdefer g.free(copy);
    for (copy) |t| if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
    std.mem.sort(Term, copy, {}, struct {
        fn less(_: void, a: Term, b: Term) bool {
            return a.variable < b.variable;
        }
    }.less);
    var first: usize = 0;
    var count: usize = 0;
    while (first < copy.len) {
        const variable = copy[first].variable;
        var sum = cert.Sum{};
        var end = first;
        while (end < copy.len and copy[end].variable == variable) : (end += 1) sum.add(copy[end].coefficient, 1);
        const coefficient = sum.exactValue() orelse return error.UnrepresentableCoefficient;
        if (coefficient != 0) {
            copy[count] = .{ .variable = variable, .coefficient = coefficient };
            count += 1;
        }
        first = end;
    }
    copy = try g.realloc(copy, count);
    return copy;
}
fn objectiveValue(m: *const Model, x: []const f64) ?f64 {
    if (x.len != m.variables.items.len) return null;
    var sum = cert.Sum{};
    sum.add(m.objective_offset, 1);
    for (x, m.variables.items) |v, b| sum.add(v, b.cost);
    return sum.value();
}
// Exact scaling of a product accumulator for source bound reconstruction.
// Values outside the fixed accumulator's domain are uncertified, never rounded.
pub fn scaleProductSum(sum: cert.Sum, factor: f64) cert.Sum {
    if (!sum.valid or !std.math.isFinite(factor)) return .{ .valid = false };
    if (factor == 0) return .{};
    const bits: u64 = @bitCast(factor);
    const biased: i32 = @intCast((bits >> 52) & 0x7ff);
    const mantissa = (bits & 0xfffffffffffff) | (if (biased == 0) @as(u64, 0) else @as(u64, 1) << 52);
    const exponent = if (biased == 0) @as(i32, -1074) else biased - 1075;
    var product: [68]u64 = @splat(0);
    var carry: u128 = 0;
    for (sum.limbs, 0..) |v, i| {
        const p = @as(u128, v) * mantissa + carry;
        product[i] = @truncate(p);
        carry = p >> 64;
    }
    if (carry != 0) return .{ .valid = false };
    var out = cert.Sum{ .negative = sum.negative != (bits >> 63 != 0) };
    const shift: usize = @intCast(if (exponent < 0) -exponent else exponent);
    const word = shift / 64;
    const bit: u6 = @intCast(shift % 64);
    if (exponent >= 0) {
        for (product, 0..) |v, i| {
            const lo = v << bit;
            const hi = if (bit == 0) @as(u64, 0) else v >> @as(u6, @intCast(64 - @as(u7, bit)));
            if (i + word < 68) out.limbs[i + word] |= lo else if (lo != 0) return .{ .valid = false };
            if (i + word + 1 < 68) out.limbs[i + word + 1] |= hi else if (hi != 0) return .{ .valid = false };
        }
    } else {
        for (product[0..word]) |v| if (v != 0) return .{ .valid = false };
        if (bit != 0 and product[word] & ((@as(u64, 1) << bit) - 1) != 0) return .{ .valid = false };
        for (&out.limbs, 0..) |*v, i| if (i + word < 68) {
            v.* = product[i + word] >> bit;
            if (bit != 0 and i + word + 1 < 68) v.* |= product[i + word + 1] << @as(u6, @intCast(64 - @as(u7, bit)));
        };
    }
    return out;
}
fn sourcePrimal(m: *const Model, x: []const f64, tol: f64) bool {
    if (x.len != m.variables.items.len or !std.math.isFinite(tol) or tol < 0) return false;
    for (x, m.variables.items) |v, b| {
        if (!std.math.isFinite(v)) return false;
        var s = cert.Sum{};
        s.add(v, 1);
        if (std.math.isFinite(b.upper) and !s.le(b.upper, tol)) return false;
        s = cert.Sum{};
        s.add(-v, 1);
        if (std.math.isFinite(b.lower) and !s.le(-b.lower, tol)) return false;
    }
    for (m.constraints.items) |r| {
        var sum = cert.Sum{};
        for (r.terms) |t| sum.add(t.coefficient, x[t.variable]);
        if (std.math.isFinite(r.upper) and !sum.le(r.upper, tol)) return false;
        sum.negative = !sum.negative;
        if (std.math.isFinite(r.lower) and !sum.le(-r.lower, tol)) return false;
    }
    return true;
}
pub const Model = struct {
    allocator: Allocator,
    variables: std.ArrayList(Variable) = .empty,
    constraints: std.ArrayList(Row) = .empty,
    quadratic: std.ArrayList(@import("sparse.zig").Entry) = .empty,
    cones: std.ArrayList(Cone) = .empty,
    objective_offset: f64 = 0,
    objective_sense: ObjectiveSense = .minimize,
    pub fn init(g: Allocator) Model {
        return .{ .allocator = g };
    }
    pub fn deinit(m: *Model) void {
        for (m.constraints.items) |r| m.allocator.free(r.terms);
        m.variables.deinit(m.allocator);
        m.constraints.deinit(m.allocator);
        m.quadratic.deinit(m.allocator);
        m.cones.deinit(m.allocator);
        m.* = undefined;
    }
    pub fn clone(m: *const Model, g: Allocator) !Model {
        var c = Model.init(g);
        errdefer c.deinit();
        try c.variables.appendSlice(g, m.variables.items);
        c.objective_offset = m.objective_offset;
        c.objective_sense = m.objective_sense;
        for (m.constraints.items) |r| _ = try c.addConstraint(r.terms, r.lower, r.upper);
        try c.setQuadratic(m.quadratic.items);
        try c.cones.appendSlice(g, m.cones.items);
        return c;
    }
    pub fn addVar(m: *Model, lower: f64, upper: f64, cost: f64) !usize {
        if (std.math.isNan(lower) or std.math.isNan(upper) or lower == inf or upper == -inf or !std.math.isFinite(cost)) return error.InvalidBounds;
        const id = m.variables.items.len;
        try m.variables.append(m.allocator, .{ .lower = lower, .upper = upper, .cost = cost });
        return id;
    }
    pub fn addBinary(m: *Model, cost: f64) !usize {
        const id = try m.addVar(0, 1, cost);
        m.variables.items[id].kind = .binary;
        return id;
    }
    pub fn addInteger(m: *Model, lower: f64, upper: f64, cost: f64) !usize {
        const id = try m.addVar(lower, upper, cost);
        m.variables.items[id].kind = .integer;
        return id;
    }
    pub fn addConstraint(m: *Model, terms: []const Term, lower: f64, upper: f64) !usize {
        if (std.math.isNan(lower) or std.math.isNan(upper) or lower == inf or upper == -inf) return error.InvalidBounds;
        for (terms) |t| if (t.variable >= m.variables.items.len or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        const copy = try coalesce(m.allocator, terms, m.variables.items.len);
        errdefer m.allocator.free(copy);
        const id = m.constraints.items.len;
        try m.constraints.append(m.allocator, .{ .terms = copy, .lower = lower, .upper = upper });
        return id;
    }
    pub fn setObjective(m: *Model, cost: []const f64) !void {
        if (cost.len != m.variables.items.len) return error.DimensionMismatch;
        for (cost) |c| if (!std.math.isFinite(c)) return error.InvalidObjective;
        for (m.variables.items, cost) |*v, c| v.cost = c;
    }
    /// P is symmetric: supply both off-diagonal entries; objective is 0.5 x'Px.
    pub fn setQuadratic(m: *Model, entries: []const @import("sparse.zig").Entry) !void {
        for (entries) |e| if (e.row >= m.variables.items.len or e.col >= m.variables.items.len or !std.math.isFinite(e.value)) return error.InvalidTerm;
        var q: std.ArrayList(@import("sparse.zig").Entry) = .empty;
        errdefer q.deinit(m.allocator);
        try q.appendSlice(m.allocator, entries);
        std.mem.sort(@import("sparse.zig").Entry, q.items, {}, struct {
            fn less(_: void, a: @import("sparse.zig").Entry, b: @import("sparse.zig").Entry) bool {
                return a.row < b.row or (a.row == b.row and a.col < b.col);
            }
        }.less);
        var first: usize = 0;
        var count: usize = 0;
        while (first < q.items.len) {
            const entry = q.items[first];
            var end = first;
            var sum = cert.Sum{};
            while (end < q.items.len and q.items[end].row == entry.row and q.items[end].col == entry.col) : (end += 1) sum.add(q.items[end].value, 1);
            const value = sum.exactValue() orelse return error.UnrepresentableCoefficient;
            if (value != 0) {
                q.items[count] = .{ .row = entry.row, .col = entry.col, .value = value };
                count += 1;
            }
            first = end;
        }
        q.items.len = count;
        m.quadratic.deinit(m.allocator);
        m.quadratic = q;
    }
    pub fn addSecondOrderCone(m: *Model, normal: usize, t1: usize, t2: usize, mu: f64) !void {
        if (normal >= m.variables.items.len or t1 >= m.variables.items.len or t2 >= m.variables.items.len or normal == t1 or normal == t2 or t1 == t2 or !std.math.isFinite(mu) or mu <= 0) return error.InvalidCone;
        try m.cones.append(m.allocator, .{ .normal = normal, .tangent1 = t1, .tangent2 = t2, .mu = mu });
    }
    pub fn canonical(m: *const Model) !Canonical {
        return Canonical.init(m);
    }
    pub fn solveLp(m: *const Model, o: simplex.Options) !LpSolution {
        return m.solveLpWarm(o, null);
    }
    pub fn solveLpWarm(m: *const Model, o: simplex.Options, basis: ?*const simplex.Basis) !LpSolution {
        if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
        var source = try m.clone(m.allocator);
        errdefer source.deinit();
        var c = try source.canonical();
        errdefer c.deinit();
        var proof = try simplex.solveWarm(m.allocator, c.problem(), o, basis);
        errdefer proof.deinit();
        var canonical_objective = cert.Sum{};
        for (proof.x, c.c) |v, cost| canonical_objective.add(v, cost);
        proof.objective = canonical_objective.value() orelse return error.NumericOverflow;
        const x = try c.reconstruct(m.allocator, proof.x, false);
        errdefer m.allocator.free(x);
        const objective = objectiveValue(&source, x) orelse return error.NumericOverflow;
        const y = try m.allocator.alloc(f64, source.constraints.items.len);
        errdefer m.allocator.free(y);
        for (y, 0..) |*v, row| {
            var sum = cert.Sum{};
            for (c.row_source, 0..) |r, i| if (r == row) {
                sum.add(c.row_sign[i], proof.y[i]);
            };
            v.* = sum.value() orelse return error.NumericOverflow;
        }
        const rc = try m.allocator.alloc(f64, source.variables.items.len);
        errdefer m.allocator.free(rc);
        for (rc, source.variables.items, 0..) |*v, var_data, j| {
            var sum = cert.Sum{};
            sum.add(var_data.cost, 1);
            for (source.constraints.items, y) |r, dual| for (r.terms) |t| if (t.variable == j) {
                sum.add(-dual, t.coefficient);
            };
            v.* = sum.value() orelse return error.NumericOverflow;
        }
        const result = LpSolution{ .allocator = m.allocator, .status = proof.status, .objective = objective, .x = x, .y = y, .rc = rc, .canonical = c, .proof = proof, .source = source };
        if (result.status != .iteration_limit and !result.verify(if (result.status == .optimal) 100 * o.tolerance else o.tolerance)) {
            return error.UncertifiedSolution;
        }
        return result;
    }
    pub fn solveMilp(m: *const Model, o: @import("milp.zig").Options) !@import("milp.zig").Solution {
        return @import("milp.zig").solve(m, o);
    }
    pub fn solveQp(m: *const Model, o: @import("qp.zig").Options) !@import("qp.zig").Solution {
        var source = try m.clone(m.allocator);
        defer source.deinit();
        return @import("qp.zig").solve(&source, o);
    }
    pub fn solveSocp(m: *const Model, o: @import("qp.zig").Options) !@import("qp.zig").Solution {
        return m.solveQp(o);
    }
    pub fn solveBarrier(m: *const Model, o: @import("barrier.zig").Options) !@import("barrier.zig").Solution {
        return @import("barrier.zig").solve(m, o);
    }
};
pub const LpSolution = struct {
    allocator: Allocator,
    status: simplex.Status,
    objective: f64,
    x: []f64,
    y: []f64,
    rc: []f64,
    canonical: Canonical,
    proof: simplex.Solution,
    source: Model,
    pub fn deinit(s: *LpSolution) void {
        s.allocator.free(s.x);
        s.allocator.free(s.y);
        s.allocator.free(s.rc);
        s.canonical.deinit();
        s.proof.deinit();
        s.source.deinit();
        s.* = undefined;
    }
    /// Explicitly canonical-only; does not authenticate source equivalence/output.
    pub fn verifyCanonical(s: LpSolution, tol: f64) bool {
        const p = s.canonical.problem();
        return switch (s.status) {
            .optimal => cert.optimal(p, s.proof.x, s.proof.y, tol),
            .infeasible => cert.infeasible(p, s.proof.farkas, tol),
            .unbounded => cert.unbounded(p, s.proof.x, s.proof.ray, tol),
            else => false,
        };
    }
    /// Authenticate original-coordinate fields, source feasibility/status, and
    /// the canonical LP witness. Source is an owned snapshot, not a borrowed model.
    /// Nonlinear source metadata is outside this verifier's supported domain.
    pub fn verify(s: LpSolution, tol: f64) bool {
        if (s.source.quadratic.items.len != 0 or s.source.cones.items.len != 0) return false;
        if (!std.math.isFinite(tol) or tol < 0 or s.status != s.proof.status or !s.verifyCanonical(tol)) return false;
        const c = s.canonical;
        const variables = s.source.variables.items;
        const rows = s.source.constraints.items;
        if (s.proof.x.len != c.n or s.proof.y.len != c.m or s.proof.rc.len != c.n) return false;
        for (variables) |v| if (!std.math.isFinite(v.cost) or std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == inf or v.upper == -inf) {
            return false;
        };
        for (rows) |r| {
            if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == inf or r.upper == -inf) return false;
            for (r.terms) |t| if (t.variable >= variables.len or !std.math.isFinite(t.coefficient)) {
                return false;
            };
        }
        if (c.row_source.len != c.m or c.row_sign.len != c.m or c.row_variable.len != c.m) return false;
        for (c.row_source, 0..) |r, i| {
            if (r >= 0) {
                if (r >= rows.len or (c.row_sign[i] != 1 and c.row_sign[i] != -1)) return false;
                const bound = if (c.row_sign[i] > 0) rows[@intCast(r)].upper else rows[@intCast(r)].lower;
                if (!std.math.isFinite(bound)) return false;
            } else if (c.row_variable[i]) |j| {
                if (r != -1 or j >= variables.len or c.row_sign[i] != 1 or !std.math.isFinite(variables[j].upper)) return false;
            } else return false;
        }
        if (s.x.len != variables.len or s.rc.len != variables.len or s.y.len != rows.len or c.first.len != variables.len or c.second.len != variables.len or c.sign.len != variables.len or c.shift.len != variables.len) return false;
        for (s.x, 0..) |v, j| {
            if (c.first[j] >= s.proof.x.len) return false;
            var sum = cert.Sum{};
            sum.add(c.shift[j], 1);
            sum.add(c.sign[j], s.proof.x[c.first[j]]);
            if (c.second[j]) |k| {
                if (k >= s.proof.x.len) return false;
                sum.add(-s.proof.x[k], 1);
            }
            const expected = sum.value() orelse return false;
            if (!std.math.isFinite(v) or v != expected) return false;
        }
        const objective = objectiveValue(&s.source, s.x) orelse return false;
        if (!std.math.isFinite(c.offset) or !std.math.isFinite(s.objective) or s.objective != objective) return false;
        var canonical_objective = cert.Sum{};
        for (s.proof.x, c.c) |v, cost| canonical_objective.add(v, cost);
        if (s.proof.objective != (canonical_objective.value() orelse return false)) return false;
        for (s.y, 0..) |v, row| {
            var sum = cert.Sum{};
            for (c.row_source, 0..) |r, i| if (r == row) {
                sum.add(c.row_sign[i], s.proof.y[i]);
            };
            if (!std.math.isFinite(v) or v != (sum.value() orelse return false)) return false;
        }
        for (s.rc, variables, 0..) |v, data, j| {
            var sum = cert.Sum{};
            sum.add(data.cost, 1);
            for (rows, s.y) |r, dual| for (r.terms) |t| if (t.variable == j) {
                sum.add(-dual, t.coefficient);
            };
            if (!std.math.isFinite(v) or v != (sum.value() orelse return false)) return false;
        }
        return switch (s.status) {
            .optimal => sourcePrimal(&s.source, s.x, tol) and s.sourceOptimal(tol),
            .infeasible => s.sourceFarkas(tol),
            .unbounded => s.sourceRay(tol),
            else => false,
        };
    }
    fn combined(s: LpSolution, j: usize, dual: bool) cert.Sum {
        var sum = cert.Sum{};
        const weights = if (dual) s.proof.y else s.proof.farkas;
        for (s.canonical.row_source, 0..) |row, i| {
            if (row >= 0) {
                for (s.source.constraints.items[@intCast(row)].terms) |t| if (t.variable == j) {
                    sum.add(s.canonical.row_sign[i] * t.coefficient, weights[i]);
                };
            } else if (s.canonical.row_variable[i] == j) sum.add(weights[i], 1);
        }
        return sum;
    }
    fn sourceBoundObjective(s: LpSolution, dual: bool) cert.Sum {
        var sum = cert.Sum{};
        const weights = if (dual) s.proof.y else s.proof.farkas;
        for (s.canonical.row_source, 0..) |row, i| {
            const bound = if (row >= 0) (if (s.canonical.row_sign[i] > 0) s.source.constraints.items[@intCast(row)].upper else -s.source.constraints.items[@intCast(row)].lower) else s.source.variables.items[s.canonical.row_variable[i].?].upper;
            sum.add(bound, weights[i]);
        }
        return sum;
    }
    fn sourceFarkas(s: LpSolution, tol: f64) bool {
        var dot = s.sourceBoundObjective(false);
        for (s.source.variables.items, 0..) |v, j| {
            const coefficient = s.combined(j, false);
            if (std.math.isFinite(v.lower)) {
                if (!coefficient.nonNegative()) return false;
                dot.merge(scaleProductSum(coefficient, -v.lower));
            } else if (std.math.isFinite(v.upper)) {
                if (!coefficient.nonPositive()) return false;
                dot.merge(scaleProductSum(coefficient, -v.upper));
            } else if (!coefficient.zero()) return false;
        }
        dot.add(tol, 1);
        return dot.valid and dot.negative and !dot.zero();
    }
    fn sourceOptimal(s: LpSolution, tol: f64) bool {
        var dual = s.sourceBoundObjective(true);
        dual.add(s.source.objective_offset, 1);
        for (s.source.variables.items, 0..) |v, j| {
            var residual = s.combined(j, true);
            residual.negative = !residual.negative;
            residual.add(v.cost, 1);
            if (std.math.isFinite(v.lower)) {
                var neg = residual;
                neg.negative = !neg.negative;
                if (!neg.le(0, tol)) return false;
                dual.merge(scaleProductSum(residual, v.lower));
            } else if (std.math.isFinite(v.upper)) {
                if (!residual.le(0, tol)) return false;
                dual.merge(scaleProductSum(residual, v.upper));
            } else {
                var neg = residual;
                neg.negative = !neg.negative;
                if (!residual.le(0, tol) or !neg.le(0, tol)) return false;
            }
        }
        const value = dual.value() orelse return false;
        if (tol == 0) {
            var gap = cert.Sum{};
            gap.add(s.source.objective_offset, 1);
            for (s.source.variables.items, s.x) |v, x| gap.add(v.cost, x);
            dual.negative = !dual.negative;
            gap.merge(dual);
            return gap.zero();
        }
        return cert.close(s.objective, value, tol);
    }
    fn sourceRay(s: LpSolution, tol: f64) bool {
        if (!sourcePrimal(&s.source, s.x, 0)) return false;
        // Check transformed directions against every original source bound/row.
        for (s.source.variables.items, 0..) |v, j| {
            const d = s.rayComponent(j) orelse return false;
            if (std.math.isFinite(v.lower) and d < 0) return false;
            if (std.math.isFinite(v.upper) and d > 0) return false;
        }
        var descent = cert.Sum{};
        for (s.source.variables.items, 0..) |v, j| descent.add(v.cost, s.rayComponent(j) orelse return false);
        for (s.source.constraints.items) |r| {
            var sum = cert.Sum{};
            for (r.terms) |t| sum.add(t.coefficient, s.rayComponent(t.variable) orelse return false);
            if (std.math.isFinite(r.upper) and !sum.nonPositive()) return false;
            if (std.math.isFinite(r.lower) and !sum.nonNegative()) return false;
        }
        descent.add(tol, 1);
        return descent.valid and descent.negative and !descent.zero();
    }
    fn rayComponent(s: LpSolution, j: usize) ?f64 {
        var sum = cert.Sum{};
        sum.add(s.canonical.sign[j], s.proof.ray[s.canonical.first[j]]);
        if (s.canonical.second[j]) |k| sum.add(-s.proof.ray[k], 1);
        return sum.exactValue();
    }
};
pub const Canonical = struct {
    allocator: Allocator,
    n: usize,
    m: usize,
    a: []f64,
    b: []f64,
    c: []f64,
    shift: []f64,
    first: []usize,
    second: []?usize,
    sign: []f64,
    row_source: []i64,
    row_sign: []f64,
    row_variable: []?usize,
    offset: f64,
    pub fn init(model: *const Model) !Canonical {
        const g = model.allocator;
        const vars = model.variables.items;
        const nv = vars.len;
        const shift = try g.alloc(f64, nv);
        errdefer g.free(shift);
        const first = try g.alloc(usize, nv);
        errdefer g.free(first);
        const second = try g.alloc(?usize, nv);
        errdefer g.free(second);
        const sign = try g.alloc(f64, nv);
        errdefer g.free(sign);
        var n: usize = 0;
        var m: usize = 0;
        var offset_sum = cert.Sum{};
        offset_sum.add(model.objective_offset, 1);
        for (vars, 0..) |v, j| {
            first[j] = n;
            n += 1;
            second[j] = null;
            if (std.math.isFinite(v.lower)) {
                shift[j] = v.lower;
                sign[j] = 1;
                if (std.math.isFinite(v.upper)) m += 1;
            } else if (std.math.isFinite(v.upper)) {
                shift[j] = v.upper;
                sign[j] = -1;
            } else {
                shift[j] = 0;
                sign[j] = 1;
                second[j] = n;
                n += 1;
            }
            offset_sum.add(shift[j], v.cost);
        }
        const offset = offset_sum.value() orelse return error.NumericOverflow;
        for (model.constraints.items) |r| {
            if (std.math.isFinite(r.upper)) m += 1;
            if (std.math.isFinite(r.lower)) m += 1;
        }
        const a = try g.alloc(f64, m * n);
        errdefer g.free(a);
        @memset(a, 0);
        const b = try g.alloc(f64, m);
        errdefer g.free(b);
        const c = try g.alloc(f64, n);
        errdefer g.free(c);
        @memset(c, 0);
        const source = try g.alloc(i64, m);
        errdefer g.free(source);
        const row_variable = try g.alloc(?usize, m);
        errdefer g.free(row_variable);
        @memset(row_variable, null);
        const rs = try g.alloc(f64, m);
        errdefer g.free(rs);
        for (vars, 0..) |v, j| {
            c[first[j]] = v.cost * sign[j];
            if (second[j]) |k| c[k] = -v.cost;
        }
        var i: usize = 0;
        for (model.constraints.items, 0..) |r, idx| {
            const terms = try coalesce(g, r.terms, nv);
            defer g.free(terms);
            const bounds = [_]f64{ r.upper, r.lower };
            const signs = [_]f64{ 1, -1 };
            for (bounds, signs) |bound, s| if (std.math.isFinite(bound)) {
                var rhs_sum = cert.Sum{};
                rhs_sum.add(bound, 1);
                for (terms) |t| {
                    rhs_sum.add(-t.coefficient, shift[t.variable]);
                    a[i * n + first[t.variable]] += s * t.coefficient * sign[t.variable];
                    if (second[t.variable]) |k| a[i * n + k] -= s * t.coefficient;
                }
                b[i] = s * (rhs_sum.value() orelse return error.NumericOverflow);
                source[i] = @intCast(idx);
                rs[i] = s;
                i += 1;
            };
        }
        for (vars, 0..) |v, j| if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper)) {
            a[i * n + first[j]] = 1;
            var bound = cert.Sum{};
            bound.add(v.upper, 1);
            bound.add(-v.lower, 1);
            b[i] = bound.value() orelse return error.NumericOverflow;
            row_variable[i] = j;
            source[i] = -1;
            rs[i] = 1;
            i += 1;
        };
        return .{ .allocator = g, .n = n, .m = m, .a = a, .b = b, .c = c, .shift = shift, .first = first, .second = second, .sign = sign, .row_source = source, .row_sign = rs, .row_variable = row_variable, .offset = offset };
    }
    pub fn deinit(c: *Canonical) void {
        const g = c.allocator;
        g.free(c.a);
        g.free(c.b);
        g.free(c.c);
        g.free(c.shift);
        g.free(c.first);
        g.free(c.second);
        g.free(c.sign);
        g.free(c.row_source);
        g.free(c.row_sign);
        g.free(c.row_variable);
        c.* = undefined;
    }
    pub fn problem(c: Canonical) cert.Problem {
        return .{ .n = c.n, .m = c.m, .a = c.a, .b = c.b, .c = c.c };
    }
    pub fn reconstruct(c: Canonical, g: Allocator, x: []const f64, ray: bool) ![]f64 {
        if (x.len != c.n) return error.DimensionMismatch;
        const out = try g.alloc(f64, c.first.len);
        errdefer g.free(out);
        for (out, 0..) |*v, j| {
            var sum = cert.Sum{};
            if (!ray) sum.add(c.shift[j], 1);
            sum.add(c.sign[j], x[c.first[j]]);
            if (c.second[j]) |k| sum.add(-x[k], 1);
            v.* = sum.value() orelse return error.NumericOverflow;
        }
        return out;
    }
};
