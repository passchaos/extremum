//! Positive-semidefinite certification of the original finite f64 Hessian.
//! No regularization or sign tolerance. Outward-rounded diagonal dominance is
//! a sufficient fast proof; otherwise exact dyadic Bareiss elimination uses
//! std's pure-Zig arbitrary-precision integers. Allocation failure fails closed.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Big = std.math.big.int.Managed;
const Dyadic = struct { mantissa: i64, exponent: i32 };
fn dyadic(value: f64) Dyadic {
    const bits: u64 = @bitCast(value);
    const biased: i32 = @intCast((bits >> 52) & 0x7ff);
    var mantissa = bits & 0x000f_ffff_ffff_ffff;
    if (biased != 0) mantissa |= @as(u64, 1) << 52;
    if (mantissa == 0) return .{ .mantissa = 0, .exponent = 0 };
    const zeros = @ctz(mantissa);
    mantissa >>= @intCast(zeros);
    const signed: i64 = @intCast(mantissa);
    return .{ .mantissa = if (bits >> 63 != 0) -signed else signed, .exponent = (if (biased == 0) @as(i32, -1074) else biased - 1075) + @as(i32, zeros) };
}
fn multiply(out: *Big, a: *const Big, b: *const Big) !void {
    // No aliasing and no optional Karatsuba allocator: every OOM propagates.
    try out.ensureCapacity(a.len() + b.len() + 1);
    var mutable = out.toMutable();
    mutable.mulNoAlias(a.toConst(), b.toConst(), null);
    out.setMetadata(mutable.positive, mutable.len);
}
/// Certifies P >= 0 as an exact real matrix of its assembled f64 entries.
/// Non-symmetric/non-finite input is rejected, not symmetrized or regularized.
pub fn ensurePsd(g: Allocator, n: usize, p: []const f64) !void {
    @setFloatMode(.strict);
    if (n != 0 and n > std.math.maxInt(usize) / n) return error.DimensionOverflow;
    if (p.len != n * n) return error.DimensionMismatch;
    for (p) |v| if (!std.math.isFinite(v)) return error.InvalidMatrix;
    var dominant = true;
    for (0..n) |i| {
        if (p[i * n + i] < 0) return error.NonConvex;
        var upper: f64 = 0;
        for (0..n) |j| if (i != j) {
            const value = p[i * n + j];
            if (value != p[j * n + i]) return error.NotSymmetric;
            // A PSD matrix with a zero diagonal must have a zero entire row.
            if (p[i * n + i] == 0 and value != 0) return error.NonConvex;
            if (value != 0) upper = std.math.nextAfter(f64, upper + @abs(value), std.math.inf(f64));
        };
        if (p[i * n + i] < upper) dominant = false;
    }
    if (dominant) return;
    try exactPsd(g, n, p);
}
fn exactPsd(g: Allocator, n: usize, p: []const f64) !void {
    var exponent: i32 = std.math.maxInt(i32);
    for (p) |v| {
        const d = dyadic(v);
        if (d.mantissa != 0) exponent = @min(exponent, d.exponent);
    }
    const a = try g.alloc(Big, p.len);
    defer g.free(a);
    var initialized: usize = 0;
    defer for (a[0..initialized]) |*v| v.deinit();
    for (a, p) |*v, entry| {
        v.* = try Big.init(g);
        initialized += 1;
        const d = dyadic(entry);
        try v.set(d.mantissa);
        if (d.mantissa != 0) try v.shiftLeft(v, @intCast(d.exponent - exponent));
    }
    var previous = try Big.initSet(g, 1);
    defer previous.deinit();
    var product = try Big.init(g);
    defer product.deinit();
    var cross = try Big.init(g);
    defer cross.deinit();
    var numerator = try Big.init(g);
    defer numerator.deinit();
    var quotient = try Big.init(g);
    defer quotient.deinit();
    var remainder = try Big.init(g);
    defer remainder.deinit();
    // The trailing matrix is a positive multiple of the exact Schur complement.
    // Symmetric pivoting permits singular PSD matrices without 1x1 pivot hacks.
    for (0..n) |k| {
        var pivot: ?usize = null;
        for (k..n) |i| {
            const diagonal = a[i * n + i];
            if (!diagonal.isPositive() and !diagonal.eqlZero()) return error.NonConvex;
            if (!diagonal.eqlZero() and pivot == null) pivot = i;
        }
        if (pivot == null) {
            for (k..n) |i| for (k..n) |j| if (!a[i * n + j].eqlZero()) {
                return error.NonConvex;
            };
            return;
        }
        const r = pivot.?;
        for (0..n) |j| a[k * n + j].swap(&a[r * n + j]);
        for (0..n) |i| a[i * n + k].swap(&a[i * n + r]);
        for (k + 1..n) |i| for (k + 1..i + 1) |j| {
            try multiply(&product, &a[i * n + j], &a[k * n + k]);
            try multiply(&cross, &a[i * n + k], &a[j * n + k]);
            try numerator.sub(&product, &cross);
            try quotient.divTrunc(&remainder, &numerator, &previous);
            // Bareiss divisions must be exact; never round an uncertain pivot.
            if (!remainder.eqlZero()) return error.UncertifiedCurvature;
            a[i * n + j].swap(&quotient);
            if (i != j) try a[j * n + i].copy(a[i * n + j].toConst());
        };
        try previous.copy(a[k * n + k].toConst());
    }
}
