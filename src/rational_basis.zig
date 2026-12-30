//! Standalone exact row recovery for Ax + s = b. Imports std only.
//! Structural columns are 0..n; slack column n+i is the i-th identity column.
//! Checked i128 arithmetic fails closed; no floating row is labelled exact.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const Rational = struct {
    num: i128,
    den: i128 = 1,
    pub const zero: Rational = .{ .num = 0 };
    pub const one: Rational = .{ .num = 1 };
    pub fn valid(q: Rational) bool {
        return q.den > 0 and q.num != std.math.minInt(i128);
    }
    pub fn isZero(q: Rational) bool {
        return q.num == 0;
    }
    fn abs(n: i128) !u128 {
        if (n == std.math.minInt(i128)) return error.Overflow;
        return @intCast(if (n < 0) -n else n);
    }
    pub fn init(num: i128, den: i128) !Rational {
        if (den == 0) return error.ZeroDenominator;
        const divisor: i128 = @intCast(std.math.gcd(try abs(num), try abs(den)));
        const n = @divExact(num, divisor);
        const d = @divExact(den, divisor);
        return .{ .num = if (d < 0) -n else n, .den = if (d < 0) -d else d };
    }
    fn times(a: i128, b: i128) !i128 {
        const p = @mulWithOverflow(a, b);
        if (p[1] != 0) return error.Overflow;
        return p[0];
    }
    pub fn add(a: Rational, b: Rational) !Rational {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        const g: i128 = @intCast(std.math.gcd(@as(u128, @intCast(a.den)), @as(u128, @intCast(b.den))));
        const p = try times(a.num, @divExact(b.den, g));
        const q = try times(b.num, @divExact(a.den, g));
        const sum = @addWithOverflow(p, q);
        if (sum[1] != 0) return error.Overflow;
        return init(sum[0], try times(a.den, @divExact(b.den, g)));
    }
    pub fn neg(a: Rational) !Rational {
        if (!a.valid()) return error.InvalidRational;
        return .{ .num = -a.num, .den = a.den };
    }
    pub fn sub(a: Rational, b: Rational) !Rational {
        return a.add(try b.neg());
    }
    pub fn mul(a: Rational, b: Rational) !Rational {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        const g1: i128 = @intCast(std.math.gcd(try abs(a.num), @as(u128, @intCast(b.den))));
        const g2: i128 = @intCast(std.math.gcd(try abs(b.num), @as(u128, @intCast(a.den))));
        return init(try times(@divExact(a.num, g1), @divExact(b.num, g2)), try times(@divExact(a.den, g2), @divExact(b.den, g1)));
    }
    pub fn div(a: Rational, b: Rational) !Rational {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        if (b.num == 0) return error.DivisionByZero;
        return a.mul(try init(b.den, b.num));
    }
    pub fn eql(a: Rational, b: Rational) !bool {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        const x = try init(a.num, a.den);
        const y = try init(b.num, b.den);
        return x.num == y.num and x.den == y.den;
    }
    /// Exact conversion of the represented binary64 value, not its decimal text.
    pub fn fromF64(value: f64) !Rational {
        if (!std.math.isFinite(value)) return error.NonFinite;
        const bits: u64 = @bitCast(value);
        const biased: i32 = @intCast((bits >> 52) & 0x7ff);
        var mant = bits & 0xfffffffffffff;
        if (biased != 0) mant |= @as(u64, 1) << 52;
        if (mant == 0) return zero;
        const zeros = @ctz(mant);
        mant >>= @intCast(zeros);
        const exponent = (if (biased == 0) @as(i32, -1074) else biased - 1075) + @as(i32, zeros);
        var n: u128 = mant;
        var d: u128 = 1;
        if (exponent >= 0) {
            if (exponent >= 127 or n > @as(u128, @intCast(std.math.maxInt(i128))) >> @as(u7, @intCast(exponent))) return error.UnrepresentableDyadic;
            n <<= @intCast(exponent);
        } else {
            if (-exponent >= 127) return error.UnrepresentableDyadic;
            d <<= @intCast(-exponent);
        }
        const signed: i128 = @intCast(n);
        return .{ .num = if (bits >> 63 != 0) -signed else signed, .den = @intCast(d) };
    }
    pub const Bounds = struct { lower: f64, upper: f64 };
    /// Tight outward binary64 enclosure, computed by integer long division.
    /// Endpoints need not themselves fit the i128 dyadic-conversion domain.
    pub fn bounds(q: Rational) !Bounds {
        @setFloatMode(.strict);
        if (!q.valid()) return error.InvalidRational;
        if (q.num == 0) return .{ .lower = 0, .upper = 0 };
        const n = try abs(q.num);
        const d: u128 = @intCast(q.den);
        var exponent: i32 = @as(i32, @intCast(128 - @clz(n))) - @as(i32, @intCast(128 - @clz(d)));
        if (exponent >= 0) {
            if (n < d << @as(u7, @intCast(exponent))) exponent -= 1;
        } else if (n << @as(u7, @intCast(-exponent)) < d) exponent -= 1;
        const numerator = if (exponent < 0) n << @as(u7, @intCast(-exponent)) else n;
        const denominator = if (exponent >= 0) d << @as(u7, @intCast(exponent)) else d;
        var remainder = numerator - denominator;
        var mantissa: u64 = @as(u64, 1) << 52;
        var bit: usize = 52;
        while (bit > 0) {
            bit -= 1;
            remainder *= 2; // remainder < denominator <= maxInt(i128).
            if (remainder >= denominator) {
                remainder -= denominator;
                mantissa |= @as(u64, 1) << @as(u6, @intCast(bit));
            }
        }
        const lo = std.math.scalbn(@as(f64, @floatFromInt(mantissa)), exponent - 52);
        const hi = std.math.scalbn(@as(f64, @floatFromInt(mantissa + @as(u64, if (remainder == 0) 0 else 1))), exponent - 52);
        if (!std.math.isFinite(lo) or !std.math.isFinite(hi)) return error.UnrepresentableFloat;
        return if (q.num < 0) .{ .lower = -hi, .upper = -lo } else .{ .lower = lo, .upper = hi };
    }
    pub fn toF64Exact(q: Rational) !f64 {
        const enclosure = try q.bounds();
        if (enclosure.lower != enclosure.upper) return error.InexactConversion;
        return enclosure.lower;
    }
};
pub const Csr = struct { ptr: []const usize, index: []const usize, value: []const Rational };
pub const Matrix = struct {
    rows: usize,
    cols: usize,
    dense: []const Rational = &.{},
    csr: ?Csr = null,
    pub fn validate(a: Matrix) !void {
        if (a.csr) |s| {
            if (a.rows == std.math.maxInt(usize) or a.dense.len != 0 or s.ptr.len != a.rows + 1 or s.index.len != s.value.len or s.ptr[0] != 0 or s.ptr[a.rows] != s.value.len) return error.InvalidMatrix;
            for (0..a.rows) |i| {
                if (s.ptr[i] > s.ptr[i + 1] or s.ptr[i + 1] > s.value.len) return error.InvalidMatrix;
                for (s.ptr[i]..s.ptr[i + 1]) |k| if (s.index[k] >= a.cols or (k > s.ptr[i] and s.index[k] <= s.index[k - 1])) {
                    return error.InvalidMatrix;
                };
            }
            for (s.value) |v| if (!v.valid()) return error.InvalidRational;
        } else {
            if (a.rows != 0 and a.cols > std.math.maxInt(usize) / a.rows) return error.DimensionOverflow;
            if (a.dense.len != a.rows * a.cols) return error.InvalidMatrix;
            for (a.dense) |v| if (!v.valid()) return error.InvalidRational;
        }
    }
    pub fn get(a: Matrix, i: usize, j: usize) Rational {
        if (a.csr) |s| {
            var lo = s.ptr[i];
            var hi = s.ptr[i + 1];
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (s.index[mid] < j) lo = mid + 1 else hi = mid;
            }
            return if (lo < s.ptr[i + 1] and s.index[lo] == j) s.value[lo] else Rational.zero;
        }
        return a.dense[i * a.cols + j];
    }
};
pub const Problem = struct {
    a: Matrix,
    b: []const Rational,
    pub fn validate(p: Problem) !void {
        try p.a.validate();
        if (p.b.len != p.a.rows) return error.DimensionMismatch;
        for (p.b) |v| if (!v.valid()) return error.InvalidRational;
        if (p.a.cols > std.math.maxInt(usize) - p.a.rows) return error.DimensionOverflow;
    }
};
pub const OwnedProblem = struct {
    allocator: Allocator,
    problem: Problem,
    values: []Rational,
    rhs: []Rational,
    pub fn deinit(p: *OwnedProblem) void {
        p.allocator.free(p.values);
        p.allocator.free(p.rhs);
        p.* = undefined;
    }
};
pub fn fromF64(g: Allocator, rows: usize, cols: usize, a: []const f64, b: []const f64) !OwnedProblem {
    if (rows != 0 and cols > std.math.maxInt(usize) / rows) return error.DimensionOverflow;
    if (cols > std.math.maxInt(usize) - rows) return error.DimensionOverflow;
    if (a.len != rows * cols or b.len != rows) return error.DimensionMismatch;
    const values = try g.alloc(Rational, a.len);
    errdefer g.free(values);
    const rhs = try g.alloc(Rational, b.len);
    errdefer g.free(rhs);
    for (values, a) |*v, x| v.* = try Rational.fromF64(x);
    for (rhs, b) |*v, x| v.* = try Rational.fromF64(x);
    return .{ .allocator = g, .problem = .{ .a = .{ .rows = rows, .cols = cols, .dense = values }, .b = rhs }, .values = values, .rhs = rhs };
}
pub const Projection = struct {
    allocator: Allocator,
    coefficients: []Rational,
    rhs: Rational,
    pub fn deinit(p: *Projection) void {
        p.allocator.free(p.coefficients);
        p.* = undefined;
    }
    pub fn verify(p: Projection, problem: Problem, lambda: []const Rational) !bool {
        try problem.validate();
        if (lambda.len != problem.a.rows or p.coefficients.len != problem.a.cols + problem.a.rows or !p.rhs.valid()) return false;
        for (lambda) |v| if (!v.valid()) return false;
        for (0..problem.a.cols) |j| {
            var sum = Rational.zero;
            for (lambda, 0..) |v, i| if (!v.isZero()) {
                sum = try sum.add(try v.mul(problem.a.get(i, j)));
            };
            if (!try sum.eql(p.coefficients[j])) return false;
        }
        var rhs = Rational.zero;
        for (lambda, problem.b, 0..) |v, b, i| {
            if (!try v.eql(p.coefficients[problem.a.cols + i])) return false;
            if (!v.isZero()) rhs = try rhs.add(try v.mul(b));
        }
        return rhs.eql(p.rhs);
    }
};
/// Exact lambda*[A I] and lambda*b; no assumption that lambda is a basis row.
pub fn project(g: Allocator, problem: Problem, lambda: []const Rational) !Projection {
    try problem.validate();
    const m = problem.a.rows;
    const n = problem.a.cols;
    if (lambda.len != m) return error.DimensionMismatch;
    const coefficients = try g.alloc(Rational, n + m);
    errdefer g.free(coefficients);
    @memset(coefficients, Rational.zero);
    var rhs = Rational.zero;
    for (lambda, 0..) |v, i| {
        if (!v.valid()) return error.InvalidRational;
        coefficients[n + i] = try Rational.init(v.num, v.den);
        if (v.isZero()) continue;
        rhs = try rhs.add(try v.mul(problem.b[i]));
        if (problem.a.csr) |s| {
            for (s.ptr[i]..s.ptr[i + 1]) |k| coefficients[s.index[k]] = try coefficients[s.index[k]].add(try v.mul(s.value[k]));
        } else {
            for (0..n) |j| {
                const a = problem.a.get(i, j);
                if (!a.isZero()) coefficients[j] = try coefficients[j].add(try v.mul(a));
            }
        }
    }
    return .{ .allocator = g, .coefficients = coefficients, .rhs = rhs };
}
pub const Options = struct { max_structural: usize = 128 };
pub const Row = struct {
    allocator: Allocator,
    lambda: []Rational,
    projection: Projection,
    support: []usize,
    basis_inverse: []usize,
    target: usize,
    target_slot: usize,
    reduced_dimension: usize,
    reduced_workspace_bytes: usize,
    pub fn deinit(r: *Row) void {
        r.allocator.free(r.lambda);
        r.projection.deinit();
        r.allocator.free(r.support);
        r.allocator.free(r.basis_inverse);
        r.* = undefined;
    }
    /// Independently replays lambda*A, lambda*b and lambda*B=e_target.
    /// The inverse map authenticates distinct basis IDs without allocating.
    pub fn verify(r: Row, problem: Problem, basis: []const usize) !bool {
        try problem.validate();
        const m = problem.a.rows;
        const n = problem.a.cols;
        const missing = std.math.maxInt(usize);
        if (basis.len != m or r.lambda.len != m or r.basis_inverse.len != n + m or r.projection.coefficients.len != n + m or r.target >= n or r.target_slot >= m) return false;
        for (basis, 0..) |id, slot| if (id >= n + m or r.basis_inverse[id] != slot) return false;
        for (r.basis_inverse, 0..) |slot, id| if (slot != missing and (slot >= m or basis[slot] != id)) return false;
        if (basis[r.target_slot] != r.target) return false;
        var cursor: usize = 0;
        for (r.lambda, 0..) |v, i| {
            if (!v.valid()) return false;
            if (r.basis_inverse[n + i] == missing) {
                if (cursor >= r.support.len or r.support[cursor] != i) return false;
                cursor += 1;
            } else if (!v.isZero()) return false;
            if (!try v.eql(r.projection.coefficients[n + i])) return false;
        }
        if (cursor != r.support.len or cursor != r.reduced_dimension) return false;
        for (0..n) |j| {
            var sum = Rational.zero;
            for (r.support) |i| if (!r.lambda[i].isZero()) {
                sum = try sum.add(try r.lambda[i].mul(problem.a.get(i, j)));
            };
            if (!try sum.eql(r.projection.coefficients[j])) return false;
        }
        for (basis, 0..) |id, slot| if (!try r.projection.coefficients[id].eql(if (slot == r.target_slot) Rational.one else Rational.zero)) return false;
        var rhs = Rational.zero;
        for (r.support) |i| if (!r.lambda[i].isZero()) {
            rhs = try rhs.add(try r.lambda[i].mul(problem.b[i]));
        };
        return rhs.eql(r.projection.rhs);
    }
};
/// Solve only the structural reduced system: every basic slack forces lambda_i=0.
/// Requires a complete nonsingular basis with no artificial columns.
pub fn recover(g: Allocator, problem: Problem, basis: []const usize, target: usize, options: Options) !Row {
    try problem.validate();
    const m = problem.a.rows;
    const n = problem.a.cols;
    if (basis.len != m) return error.InvalidBasis;
    if (target >= n) return error.InvalidTarget;
    const missing = std.math.maxInt(usize);
    const inverse = try g.alloc(usize, n + m);
    errdefer g.free(inverse);
    @memset(inverse, missing);
    var dimension: usize = 0;
    for (basis, 0..) |id, slot| {
        if (id >= n + m or inverse[id] != missing) return error.InvalidBasis;
        inverse[id] = slot;
        if (id < n) dimension += 1;
    }
    if (inverse[target] == missing) return error.TargetNotBasic;
    if (dimension > options.max_structural) return error.DimensionLimit;
    if (dimension == std.math.maxInt(usize) or dimension > std.math.maxInt(usize) / (dimension + 1) / @sizeOf(Rational)) return error.DimensionOverflow;
    const support = try g.alloc(usize, dimension);
    errdefer g.free(support);
    var count: usize = 0;
    for (0..m) |i| if (inverse[n + i] == missing) {
        support[count] = i;
        count += 1;
    };
    if (count != dimension) return error.InvalidBasis;
    const width = dimension + 1;
    const tableau = try g.alloc(Rational, dimension * width);
    defer g.free(tableau);
    var equation: usize = 0;
    for (basis) |id| if (id < n) {
        for (support, 0..) |i, j| tableau[equation * width + j] = problem.a.get(i, id);
        tableau[equation * width + dimension] = if (id == target) Rational.one else Rational.zero;
        equation += 1;
    };
    for (0..dimension) |k| {
        var pivot: ?usize = null;
        for (k..dimension) |i| if (!tableau[i * width + k].isZero()) {
            pivot = i;
            break;
        };
        const row = pivot orelse return error.SingularBasis;
        for (0..width) |j| std.mem.swap(Rational, &tableau[k * width + j], &tableau[row * width + j]);
        const divisor = tableau[k * width + k];
        for (k + 1..width) |j| tableau[k * width + j] = try tableau[k * width + j].div(divisor);
        tableau[k * width + k] = Rational.one;
        for (0..dimension) |i| if (i != k) {
            const factor = tableau[i * width + k];
            if (factor.isZero()) continue;
            for (k + 1..width) |j| tableau[i * width + j] = try tableau[i * width + j].sub(try factor.mul(tableau[k * width + j]));
            tableau[i * width + k] = Rational.zero;
        };
    }
    const lambda = try g.alloc(Rational, m);
    errdefer g.free(lambda);
    @memset(lambda, Rational.zero);
    for (support, 0..) |i, j| lambda[i] = tableau[j * width + dimension];
    var projection = try project(g, problem, lambda);
    errdefer projection.deinit();
    const result = Row{ .allocator = g, .lambda = lambda, .projection = projection, .support = support, .basis_inverse = inverse, .target = target, .target_slot = inverse[target], .reduced_dimension = dimension, .reduced_workspace_bytes = dimension * width * @sizeOf(Rational) };
    if (!try result.verify(problem, basis)) return error.InvalidRecovery;
    return result;
}
