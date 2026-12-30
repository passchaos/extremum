//! Independent verifier for min c'x, Ax <= b, x >= 0. No solver imports.
//! Floating checks are numerical evidence; Exact* routines are rational proofs.
const std = @import("std");
/// Allocation-free exact sum of finite f64 products, including underflow terms.
/// 4352 bits cover every binary64 product and up to maxInt(usize) summands.
/// Sign/magnitude arithmetic avoids cancellation; value() rounds once to f64.
pub const Sum = struct {
    limbs: [68]u64 = @splat(0),
    negative: bool = false,
    valid: bool = true,
    pub fn zero(s: Sum) bool {
        for (s.limbs) |v| if (v != 0) return false;
        return s.valid;
    }
    pub fn nonPositive(s: Sum) bool {
        return s.valid and (s.negative or s.zero());
    }
    pub fn nonNegative(s: Sum) bool {
        return s.valid and (!s.negative or s.zero());
    }
    fn parts(v: f64) struct { mant: u64, exp: i32, neg: bool } {
        const bits: u64 = @bitCast(v);
        const exp: i32 = @intCast((bits >> 52) & 0x7ff);
        return .{ .mant = (bits & 0xfffffffffffff) | (if (exp == 0) @as(u64, 0) else @as(u64, 1) << 52), .exp = if (exp == 0) -1074 else exp - 1075, .neg = bits >> 63 != 0 };
    }
    pub fn add(s: *Sum, a: f64, b: f64) void {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            s.valid = false;
            return;
        }
        if (a == 0 or b == 0) return;
        const x = parts(a);
        const y = parts(b);
        const product = @as(u128, x.mant) * y.mant;
        const shift: usize = @intCast(x.exp + y.exp + 2148);
        const word = shift / 64;
        const bit: u6 = @intCast(shift % 64);
        var term: [68]u64 = @splat(0);
        term[word] = @as(u64, @truncate(product)) << bit;
        term[word + 1] = @as(u64, @truncate(product >> 64)) << bit;
        if (bit != 0) {
            const back: u6 = @intCast(64 - @as(u7, bit));
            term[word + 1] |= @as(u64, @truncate(product)) >> back;
            term[word + 2] = @as(u64, @truncate(product >> 64)) >> back;
        }
        s.accumulate(term, x.neg != y.neg);
    }
    pub fn merge(s: *Sum, other: Sum) void {
        if (!other.valid) s.valid = false;
        s.accumulate(other.limbs, other.negative);
    }
    fn accumulate(s: *Sum, term: [68]u64, neg: bool) void {
        if (s.negative == neg) {
            var carry: u128 = 0;
            for (&s.limbs, term) |*v, t| {
                const sum = @as(u128, v.*) + t + carry;
                v.* = @truncate(sum);
                carry = sum >> 64;
            }
            if (carry != 0) s.valid = false;
        } else {
            var order: std.math.Order = .eq;
            var i: usize = 68;
            while (i > 0) {
                i -= 1;
                if (s.limbs[i] != term[i]) {
                    order = if (s.limbs[i] > term[i]) .gt else .lt;
                    break;
                }
            }
            var borrow: u1 = 0;
            for (&s.limbs, term) |*v, t| {
                const r = if (order == .lt) @subWithOverflow(t, v.*) else @subWithOverflow(v.*, t);
                const q = @subWithOverflow(r[0], @as(u64, borrow));
                v.* = q[0];
                borrow = r[1] | q[1];
            }
            if (order == .lt) s.negative = neg;
            if (order == .eq) s.negative = false;
        }
    }
    pub fn value(s: Sum) ?f64 {
        @setFloatMode(.strict);
        if (!s.valid) return null;
        var top: usize = 68;
        while (top > 0 and s.limbs[top - 1] == 0) top -= 1;
        if (top == 0) return 0;
        const high = (top - 1) * 64 + 63 - @as(usize, @intCast(@clz(s.limbs[top - 1])));
        const cut = @max(@as(usize, 1074), if (high > 52) high - 52 else 0);
        const word = cut / 64;
        const bit: u6 = @intCast(cut % 64);
        var mant = s.limbs[word] >> bit;
        if (bit != 0 and word + 1 < 68) mant |= s.limbs[word + 1] << @as(u6, @intCast(64 - @as(u7, bit)));
        const half = cut - 1;
        const half_word = half / 64;
        const half_bit: u6 = @intCast(half % 64);
        var sticky = (s.limbs[half_word] & ((@as(u64, 1) << half_bit) - 1)) != 0;
        for (s.limbs[0..half_word]) |v| sticky = sticky or v != 0;
        if ((s.limbs[half_word] & (@as(u64, 1) << half_bit)) != 0 and (sticky or mant & 1 != 0)) mant += 1;
        const v = std.math.scalbn(@as(f64, @floatFromInt(mant)), @as(i32, @intCast(cut)) - 2148);
        return if (std.math.isFinite(v)) (if (s.negative) -v else v) else null;
    }
    pub fn exactValue(s: Sum) ?f64 {
        const v = s.value() orelse return null;
        var difference = s;
        difference.add(-v, 1);
        return if (difference.zero()) v else null;
    }
    pub fn le(s: Sum, b: f64, tol: f64) bool {
        var d = s;
        d.add(-b, 1);
        d.add(-tol, 1);
        return d.nonPositive();
    }
};
pub const Problem = struct {
    n: usize,
    m: usize,
    a: []const f64,
    b: []const f64,
    c: []const f64,
    pub fn valid(p: Problem) bool {
        if (p.n != 0 and p.m > std.math.maxInt(usize) / p.n) return false;
        if (p.a.len != p.m * p.n or p.b.len != p.m or p.c.len != p.n) return false;
        return finite(p.a) and finite(p.b) and finite(p.c);
    }
};
fn finite(v: []const f64) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}
fn tolerance(t: f64) bool {
    return std.math.isFinite(t) and t >= 0;
}
pub fn close(a: f64, b: f64, tol: f64) bool {
    @setFloatMode(.strict);
    if (!std.math.isFinite(a) or !std.math.isFinite(b) or !tolerance(tol)) return false;
    var gap = Sum{};
    gap.add(a, 1);
    gap.add(-b, 1);
    if (tol == 0) return gap.zero();
    const g = gap.value() orelse return false;
    const scale = @max(1, @max(@abs(a), @abs(b)));
    const threshold = tol * (1 / scale + @abs(a) / scale + @abs(b) / scale);
    return std.math.isFinite(threshold) and @abs(g) / scale <= threshold;
}
pub fn primal(p: Problem, x: []const f64, tol: f64) bool {
    if (!p.valid() or x.len != p.n or !finite(x) or !tolerance(tol)) return false;
    for (x) |v| if (v < -tol) return false;
    for (p.b, 0..) |b, i| {
        var sum = Sum{};
        for (x, 0..) |v, j| sum.add(p.a[i * p.n + j], v);
        if (!sum.le(b, tol)) return false;
    }
    return true;
}
pub fn optimal(p: Problem, x: []const f64, y: []const f64, tol: f64) bool {
    if (!primal(p, x, tol) or y.len != p.m or !finite(y)) return false;
    var dual = Sum{};
    var obj = Sum{};
    var gap = Sum{};
    for (y, p.b) |v, b| {
        if (v > tol) return false;
        dual.add(v, b);
        gap.add(-v, b);
    }
    for (p.c, x, 0..) |c, v, j| {
        var aty = Sum{};
        for (y, 0..) |w, i| aty.add(p.a[i * p.n + j], w);
        if (!aty.le(c, tol)) return false;
        obj.add(c, v);
        gap.add(c, v);
    }
    const a = obj.value() orelse return false;
    const b = dual.value() orelse return false;
    if (tol == 0) return gap.zero();
    const g = gap.value() orelse return false;
    const scale = @max(1, @max(@abs(a), @abs(b)));
    const threshold = tol * (1 / scale + @abs(a) / scale + @abs(b) / scale);
    return std.math.isFinite(threshold) and @abs(g) / scale <= threshold;
}
/// Strict recession/Farkas signs are never relaxed by the numerical tolerance.
pub fn infeasible(p: Problem, y: []const f64, tol: f64) bool {
    if (!p.valid() or y.len != p.m or !finite(y) or !tolerance(tol)) return false;
    var dot = Sum{};
    for (y, p.b) |v, b| {
        if (v < 0) return false;
        dot.add(v, b);
    }
    for (0..p.n) |j| {
        var s = Sum{};
        for (y, 0..) |v, i| s.add(p.a[i * p.n + j], v);
        if (!s.nonNegative()) return false;
    }
    dot.add(tol, 1);
    return dot.valid and dot.negative and !dot.zero();
}
pub fn unbounded(p: Problem, x: []const f64, ray: []const f64, tol: f64) bool {
    if (!tolerance(tol) or !primal(p, x, 0) or ray.len != p.n or !finite(ray)) return false;
    var descent = Sum{};
    for (ray, p.c) |v, c| {
        if (v < 0) return false;
        descent.add(v, c);
    }
    for (0..p.m) |i| {
        var s = Sum{};
        for (ray, 0..) |v, j| s.add(p.a[i * p.n + j], v);
        if (!s.nonPositive()) return false;
    }
    descent.add(tol, 1);
    return descent.valid and descent.negative and !descent.zero();
}
/// Checked, reduced i128 rational arithmetic. Overflow fails closed, never wraps.
/// The representable domain excludes minInt(i128), simplifying audited gcd/sign.
pub const Rational = struct {
    num: i128,
    den: i128 = 1,
    pub const zero: Rational = .{ .num = 0 };
    fn magnitude(v: i128) !u128 {
        if (v == std.math.minInt(i128)) return error.Overflow;
        return @intCast(if (v < 0) -v else v);
    }
    pub fn init(num: i128, den: i128) !Rational {
        if (den == 0) return error.ZeroDenominator;
        const g = std.math.gcd(try magnitude(num), try magnitude(den));
        const d: i128 = @intCast(g);
        const n = @divExact(num, d);
        const q = @divExact(den, d);
        return .{ .num = if (q < 0) -n else n, .den = if (q < 0) -q else q };
    }
    fn mulInt(a: i128, b: i128) !i128 {
        const r = @mulWithOverflow(a, b);
        if (r[1] != 0) return error.Overflow;
        return r[0];
    }
    pub fn add(a: Rational, b: Rational) !Rational {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        const g: i128 = @intCast(std.math.gcd(@as(u128, @intCast(a.den)), @as(u128, @intCast(b.den))));
        const x = try mulInt(a.num, @divExact(b.den, g));
        const y = try mulInt(b.num, @divExact(a.den, g));
        const r = @addWithOverflow(x, y);
        if (r[1] != 0) return error.Overflow;
        return init(r[0], try mulInt(a.den, @divExact(b.den, g)));
    }
    pub fn mul(a: Rational, b: Rational) !Rational {
        if (!a.valid() or !b.valid()) return error.InvalidRational;
        const g1: i128 = @intCast(std.math.gcd(try magnitude(a.num), @as(u128, @intCast(b.den))));
        const g2: i128 = @intCast(std.math.gcd(try magnitude(b.num), @as(u128, @intCast(a.den))));
        return init(try mulInt(@divExact(a.num, g1), @divExact(b.num, g2)), try mulInt(@divExact(a.den, g2), @divExact(b.den, g1)));
    }
    pub fn valid(r: Rational) bool {
        return r.den > 0 and r.num != std.math.minInt(i128);
    }
};
pub const ExactProblem = struct { n: usize, m: usize, a: []const Rational, b: []const Rational };
/// Exact proof checker for lemma QF_LRA/QF_LIA. No tolerance, no allocation.
pub fn exactFarkas(p: ExactProblem, y: []const Rational) !bool {
    if (p.n != 0 and p.m > std.math.maxInt(usize) / p.n) return false;
    if (p.a.len != p.m * p.n or p.b.len != p.m or y.len != p.m) return false;
    for (p.a) |v| if (!v.valid()) return false;
    for (p.b) |v| if (!v.valid()) return false;
    var dot = Rational.zero;
    for (y, p.b) |v, b| {
        if (!v.valid() or v.num < 0) return false;
        dot = try dot.add(try v.mul(b));
    }
    if (dot.num >= 0) return false;
    for (0..p.n) |j| {
        var sum = Rational.zero;
        for (y, 0..) |v, i| sum = try sum.add(try v.mul(p.a[i * p.n + j]));
        if (sum.num < 0) return false;
    }
    return true;
}
/// Optional exact primal/dual and recession proof verification in the same
/// checked arithmetic domain; suitable for independent rational proof replay.
pub const ExactLp = struct { n: usize, m: usize, a: []const Rational, b: []const Rational, c: []const Rational };
fn exactShape(p: ExactLp) bool {
    if (p.n != 0 and p.m > std.math.maxInt(usize) / p.n) return false;
    if (p.a.len != p.n * p.m or p.b.len != p.m or p.c.len != p.n) return false;
    for (p.a) |v| if (!v.valid()) return false;
    for (p.b) |v| if (!v.valid()) return false;
    for (p.c) |v| if (!v.valid()) return false;
    return true;
}
fn subtract(a: Rational, b: Rational) !Rational {
    return a.add(.{ .num = -b.num, .den = b.den });
}
pub fn exactPrimal(p: ExactLp, x: []const Rational) !bool {
    if (!exactShape(p) or x.len != p.n) return false;
    for (x) |v| if (!v.valid() or v.num < 0) return false;
    for (p.b, 0..) |b, i| {
        var s = Rational.zero;
        for (x, 0..) |v, j| s = try s.add(try v.mul(p.a[i * p.n + j]));
        if ((try subtract(s, b)).num > 0) return false;
    }
    return true;
}
pub fn exactOptimal(p: ExactLp, x: []const Rational, y: []const Rational) !bool {
    if (!try exactPrimal(p, x) or y.len != p.m) return false;
    var dual = Rational.zero;
    var obj = Rational.zero;
    for (y, p.b) |v, b| {
        if (!v.valid() or v.num > 0) return false;
        dual = try dual.add(try v.mul(b));
    }
    for (x, p.c, 0..) |v, c, j| {
        var s = Rational.zero;
        for (y, 0..) |w, i| s = try s.add(try w.mul(p.a[i * p.n + j]));
        if ((try subtract(s, c)).num > 0) return false;
        obj = try obj.add(try v.mul(c));
    }
    return (try subtract(obj, dual)).num == 0;
}
pub fn exactUnbounded(p: ExactLp, x: []const Rational, ray: []const Rational) !bool {
    if (!try exactPrimal(p, x) or ray.len != p.n) return false;
    var descent = Rational.zero;
    for (ray, p.c) |v, c| {
        if (!v.valid() or v.num < 0) return false;
        descent = try descent.add(try v.mul(c));
    }
    if (descent.num >= 0) return false;
    for (0..p.m) |i| {
        var s = Rational.zero;
        for (ray, 0..) |v, j| s = try s.add(try v.mul(p.a[i * p.n + j]));
        if (s.num > 0) return false;
    }
    return true;
}
