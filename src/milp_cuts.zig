//! Outward-rounded cut arithmetic and exact source/tableau admission checks.
//! Approximate dictionary rows are not silently treated as exact identities.
const std = @import("std");
const cert = @import("certificate.zig");
const model = @import("model.zig");

pub fn roundLower(sum: cert.Sum) ?f64 {
    const value = sum.value() orelse return null;
    var difference = sum;
    difference.add(-value, 1);
    return if (difference.negative and !difference.zero()) std.math.nextAfter(f64, value, -model.inf) else value;
}
pub fn roundUpper(sum: cert.Sum) ?f64 {
    const value = sum.value() orelse return null;
    var difference = sum;
    difference.add(-value, 1);
    return if (!difference.negative and !difference.zero()) std.math.nextAfter(f64, value, model.inf) else value;
}
fn subtract(a: cert.Sum, b: cert.Sum) cert.Sum {
    var result = a;
    var negative = b;
    negative.negative = !negative.negative;
    result.merge(negative);
    return result;
}
fn oneMinus(a: cert.Sum) cert.Sum {
    var result = a;
    result.negative = !result.negative;
    result.add(1, 1);
    return result;
}
fn quotientUpper(n: f64, d: f64) ?f64 {
    const q = n / d;
    if (!std.math.isFinite(q)) return null;
    var residual = cert.Sum{};
    residual.add(q, d);
    residual.add(-n, 1);
    return if (residual.nonNegative()) q else std.math.nextAfter(f64, q, model.inf);
}
fn quotientLower(n: f64, d: f64) ?f64 {
    const q = n / d;
    if (!std.math.isFinite(q)) return null;
    var residual = cert.Sum{};
    residual.add(q, d);
    residual.add(-n, 1);
    return if (residual.nonPositive()) q else std.math.nextAfter(f64, q, -model.inf);
}
fn fraction(value: f64) ?cert.Sum {
    if (!std.math.isFinite(value)) return null;
    var result = cert.Sum{};
    result.add(value, 1);
    result.add(-@floor(value), 1);
    return result;
}
/// Upper coefficients weaken a >= GMI cut because nonbasic variables are >=0.
pub fn gmiUpper(a: f64, b: f64, integer: bool) ?f64 {
    @setFloatMode(.strict);
    const f = fraction(b) orelse return null;
    if (f.zero()) return null;
    var numerator: cert.Sum = undefined;
    var denominator: cert.Sum = undefined;
    if (integer) {
        const t = fraction(a) orelse return null;
        if (subtract(t, f).nonPositive()) {
            numerator = t;
            denominator = f;
        } else {
            numerator = oneMinus(t);
            denominator = oneMinus(f);
        }
    } else {
        if (!std.math.isFinite(a)) return null;
        numerator = .{};
        numerator.add(@abs(a), 1);
        denominator = if (a >= 0) f else oneMinus(f);
    }
    if (numerator.zero()) return 0;
    const n = roundUpper(numerator) orelse return null;
    const d = roundLower(denominator) orelse return null;
    if (n < 0 or d <= 0) return null;
    return quotientUpper(n, d);
}
/// Lower coefficients weaken a <= MIR cut in nonnegative shifted coordinates.
pub fn mirLower(a: f64, b: f64, integer: bool) ?f64 {
    @setFloatMode(.strict);
    const f = fraction(b) orelse return null;
    if (f.zero() or !std.math.isFinite(a)) return null;
    const denominator = oneMinus(f);
    if (!integer) {
        if (a >= 0) return 0;
        const d = roundLower(denominator) orelse return null;
        if (d <= 0) return null;
        return quotientLower(a, d);
    }
    const excess = subtract(fraction(a) orelse return null, f);
    if (excess.nonPositive()) return @floor(a);
    const n = roundLower(excess) orelse return null;
    const d = roundUpper(denominator) orelse return null;
    if (n < 0 or d <= 0) return null;
    const q = quotientLower(n, d) orelse return null;
    var sum = cert.Sum{};
    sum.add(@floor(a), 1);
    sum.add(q, 1);
    return roundLower(sum);
}
/// Prove the shifted nonnegative canonical rows equal the actual source rows.
pub fn canonicalExact(m: *const model.Model, lp: *const model.LpSolution) bool {
    const c = lp.canonical;
    const n = m.variables.items.len;
    if (n != 0 and c.m > std.math.maxInt(usize) / n) return false;
    if (c.n != n or c.a.len != c.m * n or c.b.len != c.m or c.row_source.len != c.m or c.row_sign.len != c.m or c.row_variable.len != c.m or c.first.len != n or c.second.len != n or c.sign.len != n or c.shift.len != n) return false;
    for (m.variables.items, 0..) |v, j| {
        if (!std.math.isFinite(v.lower) or c.first[j] != j or c.second[j] != null or c.sign[j] != 1 or c.shift[j] != v.lower) return false;
        if (v.kind != .continuous and v.lower != @round(v.lower)) return false;
    }
    for (c.row_source, 0..) |source, row| {
        const sign = c.row_sign[row];
        var terms: []const model.Term = &.{};
        var upper_var: ?usize = null;
        var bound: f64 = undefined;
        if (source >= 0) {
            if (source >= m.constraints.items.len or (sign != 1 and sign != -1)) return false;
            const r = m.constraints.items[@intCast(source)];
            terms = r.terms;
            bound = if (sign > 0) r.upper else r.lower;
        } else {
            upper_var = c.row_variable[row];
            if (source != -1 or upper_var == null or upper_var.? >= n or sign != 1) return false;
            bound = m.variables.items[upper_var.?].upper;
        }
        if (!std.math.isFinite(bound)) return false;
        var rhs = cert.Sum{};
        rhs.add(bound, sign);
        for (m.variables.items, 0..) |v, j| {
            var coefficient: f64 = if (upper_var == j) 1 else 0;
            for (terms) |t| if (t.variable == j) {
                coefficient = sign * t.coefficient;
            };
            if (c.a[row * n + j] != coefficient) return false;
            rhs.add(-coefficient, v.lower);
        }
        rhs.add(-c.b[row], 1);
        if (!rhs.zero()) return false;
    }
    return true;
}
/// Recover the row multipliers from nonbasic slack coefficients, then verify
/// lambda*A and lambda*b exactly, including every basic structural column.
pub fn tableauExact(lp: *const model.LpSolution, row: usize, weights: []f64) bool {
    const c = lp.canonical;
    const basis = lp.proof.basis orelse return false;
    if (c.n > std.math.maxInt(usize) - 2 or (c.n != 0 and c.m > std.math.maxInt(usize) / c.n)) return false;
    const width = c.n + 2;
    if (c.m > std.math.maxInt(usize) - 2 or c.m + 2 > std.math.maxInt(usize) / width) return false;
    // Dictionary snapshots retain the objective and artificial-objective rows.
    if (basis.n != c.n or basis.m != c.m or basis.basic.len != c.m or weights.len != c.m or c.a.len != c.m * c.n or c.b.len != c.m or row >= basis.basic.len or basis.tableau.len != (c.m + 2) * width or basis.nonbasic.len != c.n + 1) return false;
    @memset(weights, 0);
    const id = basis.basic[row];
    if (id < 0 or id >= c.n) return false;
    for (basis.nonbasic, 0..) |nonbasic, col| if (nonbasic >= c.n) {
        const r: usize = @intCast(nonbasic - @as(i64, @intCast(c.n)));
        if (r >= c.m) return false;
        weights[r] = basis.tableau[row * width + col];
    };
    var rhs = cert.Sum{};
    for (weights, c.b) |w, b| rhs.add(w, b);
    rhs.add(-basis.tableau[row * width + c.n + 1], 1);
    if (!rhs.zero()) return false;
    for (0..c.n) |j| {
        var expected: f64 = if (id == j) 1 else 0;
        for (basis.nonbasic, 0..) |nonbasic, col| if (nonbasic == j) {
            expected = basis.tableau[row * width + col];
        };
        var coefficient = cert.Sum{};
        for (weights, 0..) |w, r| coefficient.add(w, c.a[r * c.n + j]);
        coefficient.add(-expected, 1);
        if (!coefficient.zero()) return false;
    }
    return true;
}
