const std = @import("std");
const rb = @import("rational_basis.zig");
const R = rb.Rational;
const g = std.testing.allocator;
fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}
fn equal(actual: R, n: i128, d: i128) !void {
    try std.testing.expect(try actual.eql(q(n, d)));
}
const Wide = struct { n: i512, d: i512 = 1 };
fn wide(r: R) Wide {
    return .{ .n = r.num, .d = r.den };
}
fn add(a: Wide, b: Wide) Wide {
    return .{ .n = a.n * b.d + b.n * a.d, .d = a.d * b.d };
}
fn neg(a: Wide) Wide {
    return .{ .n = -a.n, .d = a.d };
}
fn mul(a: Wide, b: Wide) Wide {
    return .{ .n = a.n * b.n, .d = a.d * b.d };
}
fn div(a: Wide, b: Wide) Wide {
    return .{ .n = a.n * b.d, .d = a.d * b.n };
}
fn equalWide(a: R, b: Wide) !void {
    try std.testing.expect(@as(i512, a.num) * b.d == b.n * @as(i512, a.den));
}
fn floatWide(value: f64) Wide {
    const bits: u64 = @bitCast(value);
    const biased: i32 = @intCast((bits >> 52) & 0x7ff);
    const mantissa = (bits & 0xfffffffffffff) | (if (biased == 0) @as(u64, 0) else @as(u64, 1) << 52);
    if (mantissa == 0) return .{ .n = 0 };
    const exponent: i32 = if (biased == 0) -1074 else biased - 1075;
    const n: i512 = if (bits >> 63 != 0) -@as(i512, mantissa) else @as(i512, mantissa);
    // The tested outward endpoints are in [2^-179, 2^127], within i512.
    return if (exponent >= 0) .{ .n = n << @as(u9, @intCast(exponent)) } else .{ .n = n, .d = @as(i512, 1) << @as(u9, @intCast(-exponent)) };
}
fn checkBounds(r: R) !void {
    const b = try r.bounds();
    const lower = floatWide(b.lower);
    const upper = floatWide(b.upper);
    try std.testing.expect(@as(i512, r.num) * lower.d >= lower.n * @as(i512, r.den));
    try std.testing.expect(@as(i512, r.num) * upper.d <= upper.n * @as(i512, r.den));
    try std.testing.expect(std.math.isFinite(b.lower) and std.math.isFinite(b.upper));
    if (b.lower != b.upper) try std.testing.expectEqual(b.upper, std.math.nextAfter(f64, b.lower, std.math.inf(f64)));
}
test "rational arithmetic checked reduced operations and failures" {
    try equal(try q(2, 3).add(q(1, 6)), 5, 6);
    try equal(try q(2, 3).sub(q(1, 6)), 1, 2);
    try equal(try q(2, 3).mul(q(9, 4)), 3, 2);
    try equal(try q(2, 3).div(q(-4, 5)), -5, 6);
    try equal(try q(0, 7).mul(q(std.math.maxInt(i128), 1)), 0, 1);
    try std.testing.expect(try (R{ .num = 2, .den = 4 }).eql(q(1, 2)));
    try std.testing.expectError(error.ZeroDenominator, R.init(1, 0));
    try std.testing.expectError(error.Overflow, R.init(std.math.minInt(i128), 1));
    try std.testing.expectError(error.Overflow, R.init(1, std.math.minInt(i128)));
    try std.testing.expectError(error.Overflow, q(std.math.maxInt(i128), 1).add(R.one));
    try std.testing.expectError(error.Overflow, q(std.math.maxInt(i128), 1).mul(q(2, 1)));
    try std.testing.expectError(error.DivisionByZero, R.one.div(R.zero));
    try std.testing.expectError(error.InvalidRational, (R{ .num = 1, .den = 0 }).add(R.one));
}
test "exact f64 dyadics and conversion-domain boundaries" {
    try equal(try R.fromF64(0), 0, 1);
    try equal(try R.fromF64(-0.0), 0, 1);
    try equal(try R.fromF64(0.5), 1, 2);
    try equal(try R.fromF64(-1.25), -5, 4);
    try equal(try R.fromF64(0.1), 3602879701896397, 36028797018963968);
    try equal(try R.fromF64(0x1p126), @as(i128, 1) << 126, 1);
    try equal(try R.fromF64(0x1p-126), 1, @as(i128, 1) << 126);
    try std.testing.expectError(error.UnrepresentableDyadic, R.fromF64(0x1p127));
    try std.testing.expectError(error.UnrepresentableDyadic, R.fromF64(0x1p-127));
    try std.testing.expectError(error.UnrepresentableDyadic, R.fromF64(std.math.floatTrueMin(f64)));
    try std.testing.expectError(error.NonFinite, R.fromF64(std.math.inf(f64)));
    try std.testing.expectError(error.NonFinite, R.fromF64(std.math.nan(f64)));
    try std.testing.expect(!try (try R.fromF64(1.0 / 9.0)).eql(q(1, 9)));
}
test "outward rational-to-f64 conversion is tight and never labelled exact" {
    for ([_]R{ q(1, 9), q(-1, 9), q(1, 3), q(-1, 3), q(7, 11), q(-7, 11), q(std.math.maxInt(i128), 1), q(1, std.math.maxInt(i128)), q(-1, std.math.maxInt(i128)), q(std.math.maxInt(i128) - 1, std.math.maxInt(i128)), q(-std.math.maxInt(i128), 19) }) |r| try checkBounds(r);
    try std.testing.expectEqual(@as(f64, 0.125), try q(1, 8).toF64Exact());
    try std.testing.expectEqual(@as(f64, 0x1p126), try q(@as(i128, 1) << 126, 1).toF64Exact());
    try std.testing.expectError(error.InexactConversion, q(1, 9).toF64Exact());
    try std.testing.expectError(error.InexactConversion, q(std.math.maxInt(i128), 1).toF64Exact());
    try std.testing.expectError(error.InvalidRational, (R{ .num = 1, .den = 0 }).bounds());
    try checkBounds(R.zero);
    for (0..129) |ni| for (1..65) |di| {
        try checkBounds(q(@as(i128, @intCast(ni)) - 64, @intCast(di)));
    };
    var prng = std.Random.DefaultPrng.init(0xface239);
    const random = prng.random();
    for (0..2000) |_| {
        const n = random.intRangeAtMost(i128, -std.math.maxInt(i128), std.math.maxInt(i128));
        const d = random.intRangeAtMost(i128, 1, std.math.maxInt(i128));
        try checkBounds(q(n, d));
    }
}
test "exhaustive one-dimensional rational basis and RHS oracle" {
    for (0..9) |ni| for (1..5) |d| for (0..7) |bi| {
        const a = q(@as(i128, @intCast(ni)) - 4, @intCast(d));
        const b = q(@as(i128, @intCast(bi)) - 3, 2);
        const p = rb.Problem{ .a = .{ .rows = 1, .cols = 1, .dense = &.{a} }, .b = &.{b} };
        if (a.isZero()) {
            try std.testing.expectError(error.SingularBasis, rb.recover(g, p, &.{0}, 0, .{}));
            continue;
        }
        var row = try rb.recover(g, p, &.{0}, 0, .{});
        defer row.deinit();
        try std.testing.expect(try row.verify(p, &.{0}));
        try equalWide(row.lambda[0], div(.{ .n = 1 }, wide(a)));
        try equalWide(row.projection.rhs, div(wide(b), wide(a)));
        try equal(row.projection.coefficients[0], 1, 1);
    };
}
test "exhaustive 2x2 rational bases dense CSR versus i512 adjugate oracle" {
    const values = [_]R{ q(-1, 1), R.zero, R.one, q(1, 2), q(-1, 2), q(2, 1) };
    for (values) |a| for (values) |b| for (values) |c| for (values) |d| {
        const dense = [_]R{ a, b, c, d };
        const rhs = [_]R{ q(1, 3), q(-2, 5) };
        const determinant = add(mul(wide(a), wide(d)), neg(mul(wide(b), wide(c))));
        var ptr = [_]usize{ 0, 0, 0 };
        var indices: [4]usize = undefined;
        var sparse: [4]R = undefined;
        var count: usize = 0;
        for (0..2) |i| {
            for (0..2) |j| if (!dense[2 * i + j].isZero()) {
                indices[count] = j;
                sparse[count] = dense[2 * i + j];
                count += 1;
            };
            ptr[i + 1] = count;
        }
        const matrices = [_]rb.Matrix{ .{ .rows = 2, .cols = 2, .dense = &dense }, .{ .rows = 2, .cols = 2, .csr = .{ .ptr = &ptr, .index = indices[0..count], .value = sparse[0..count] } } };
        for (matrices) |matrix| for (0..2) |target| {
            const p = rb.Problem{ .a = matrix, .b = &rhs };
            if (determinant.n == 0) {
                try std.testing.expectError(error.SingularBasis, rb.recover(g, p, &.{ 0, 1 }, target, .{}));
                continue;
            }
            var row = try rb.recover(g, p, &.{ 0, 1 }, target, .{});
            defer row.deinit();
            const lambda0 = div(if (target == 0) wide(d) else neg(wide(c)), determinant);
            const lambda1 = div(if (target == 0) neg(wide(b)) else wide(a), determinant);
            try equalWide(row.lambda[0], lambda0);
            try equalWide(row.lambda[1], lambda1);
            try equalWide(row.projection.rhs, add(mul(lambda0, wide(rhs[0])), mul(lambda1, wide(rhs[1]))));
            try std.testing.expect(try row.verify(p, &.{ 0, 1 }));
        };
    };
}
test "basis order pivoting basic slack zero multipliers and non-dyadic rows" {
    const p = rb.Problem{ .a = .{ .rows = 3, .cols = 3, .dense = &.{ R.zero, q(9, 1), q(2, 1), R.one, R.one, q(3, 1), q(7, 1), q(-2, 1), q(4, 1) } }, .b = &.{ q(7, 1), R.one, q(10, 1) } };
    // Basic slack n+2 forces lambda_2=0; target column0 forces lambda=( -1/9,1,0).
    var row = try rb.recover(g, p, &.{ 1, 5, 0 }, 0, .{});
    defer row.deinit();
    try equal(row.lambda[0], -1, 9);
    try equal(row.lambda[1], 1, 1);
    try equal(row.lambda[2], 0, 1);
    try equal(row.projection.rhs, 2, 9);
    try equal(row.projection.coefficients[2], 25, 9);
    try std.testing.expectEqual(@as(usize, 2), row.target_slot);
    try std.testing.expectEqual(@as(usize, 2), row.reduced_dimension);
    try std.testing.expect(try row.verify(p, &.{ 1, 5, 0 }));
    for ([_]i128{ 3, 7, 9, 11 }) |denominator| {
        const one = rb.Problem{ .a = .{ .rows = 1, .cols = 2, .dense = &.{ q(denominator, 1), q(2, 1) } }, .b = &.{q(5, 1)} };
        var result = try rb.recover(g, one, &.{0}, 0, .{});
        defer result.deinit();
        try equal(result.lambda[0], 1, denominator);
        try equal(result.projection.coefficients[1], 2, denominator);
        try equal(result.projection.rhs, 5, denominator);
    }
}
test "K8-like determinant nine basis reduces a 128-row system to dimension two" {
    var a: [128 * 3]R = @splat(R.zero);
    var b: [128]R = @splat(R.zero);
    var basis: [128]usize = undefined;
    a[0] = R.one;
    a[1] = R.one;
    a[2] = q(2, 1);
    a[4] = q(9, 1);
    a[5] = q(-1, 1);
    b[0] = R.one;
    b[1] = q(7, 1);
    basis[0] = 0;
    basis[1] = 1;
    for (2..128) |i| {
        basis[i] = 3 + i;
        a[3 * i + 2] = q(@intCast(i), 1);
        b[i] = q(@intCast(i), 1);
    }
    const p = rb.Problem{ .a = .{ .rows = 128, .cols = 3, .dense = &a }, .b = &b };
    var row = try rb.recover(g, p, &basis, 0, .{});
    defer row.deinit();
    try equal(row.lambda[0], 1, 1);
    try equal(row.lambda[1], -1, 9);
    for (row.lambda[2..]) |v| try equal(v, 0, 1);
    try equal(row.projection.coefficients[2], 19, 9);
    try equal(row.projection.rhs, 2, 9);
    try std.testing.expectEqual(@as(usize, 192), row.reduced_workspace_bytes);
    try std.testing.expect(try row.verify(p, &basis));
}
test "standalone exact projection and tamper rejection" {
    const p = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ q(1, 2), q(1, 3), q(2, 1), q(-1, 1) } }, .b = &.{ q(3, 7), q(-5, 2) } };
    const lambda = [_]R{ q(4, 5), q(-1, 11) };
    var projection = try rb.project(g, p, &lambda);
    defer projection.deinit();
    try equal(projection.coefficients[0], 12, 55);
    try equal(projection.coefficients[1], 59, 165);
    try equal(projection.rhs, 439, 770);
    try std.testing.expect(try projection.verify(p, &lambda));
    projection.coefficients[0] = R.zero;
    try std.testing.expect(!try projection.verify(p, &lambda));
}
test "row proof rejects lambda coefficient RHS basis and support tampering" {
    const p = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ R.one, R.one, R.zero, q(9, 1) } }, .b = &.{ R.one, q(7, 1) } };
    var row = try rb.recover(g, p, &.{ 0, 1 }, 0, .{});
    defer row.deinit();
    try std.testing.expect(try row.verify(p, &.{ 0, 1 }));
    row.lambda[1] = R.zero;
    try std.testing.expect(!try row.verify(p, &.{ 0, 1 }));
    row.lambda[1] = q(-1, 9);
    row.projection.rhs = R.zero;
    try std.testing.expect(!try row.verify(p, &.{ 0, 1 }));
    row.projection.rhs = q(2, 9);
    row.projection.coefficients[0] = R.zero;
    try std.testing.expect(!try row.verify(p, &.{ 0, 1 }));
    row.projection.coefficients[0] = R.one;
    row.support[0] = 1;
    try std.testing.expect(!try row.verify(p, &.{ 0, 1 }));
    row.support[0] = 0;
    try std.testing.expect(!try row.verify(p, &.{ 0, 0 }));
    try std.testing.expect(!try row.verify(p, &.{ 1, 0 }));
    row.basis_inverse[0] = 1;
    try std.testing.expect(!try row.verify(p, &.{ 0, 1 }));
}
test "invalid matrices bases singular overflow and dimension limits fail closed" {
    const p = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ R.one, R.one, R.one, R.one } }, .b = &.{ R.one, R.one } };
    try std.testing.expectError(error.SingularBasis, rb.recover(g, p, &.{ 0, 1 }, 0, .{}));
    try std.testing.expectError(error.InvalidBasis, rb.recover(g, p, &.{ 0, 0 }, 0, .{}));
    try std.testing.expectError(error.InvalidBasis, rb.recover(g, p, &.{ 0, 9 }, 0, .{}));
    try std.testing.expectError(error.InvalidBasis, rb.recover(g, p, &.{0}, 0, .{}));
    try std.testing.expectError(error.InvalidTarget, rb.recover(g, p, &.{ 0, 1 }, 2, .{}));
    try std.testing.expectError(error.TargetNotBasic, rb.recover(g, p, &.{ 2, 3 }, 0, .{}));
    try std.testing.expectError(error.DimensionLimit, rb.recover(g, p, &.{ 0, 1 }, 0, .{ .max_structural = 1 }));
    const invalid = rb.Problem{ .a = .{ .rows = 1, .cols = 1, .dense = &.{.{ .num = 1, .den = 0 }} }, .b = &.{R.one} };
    try std.testing.expectError(error.InvalidRational, rb.recover(g, invalid, &.{0}, 0, .{}));
    const malformed = rb.Matrix{ .rows = 1, .cols = 2, .csr = .{ .ptr = &.{ 0, 2 }, .index = &.{ 0, 0 }, .value = &.{ R.one, R.one } } };
    try std.testing.expectError(error.InvalidMatrix, malformed.validate());
    try std.testing.expectError(error.DimensionOverflow, (rb.Matrix{ .rows = std.math.maxInt(usize), .cols = 2 }).validate());
    const large = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ q(std.math.maxInt(i128), 1), R.one, R.one, q(-std.math.maxInt(i128), 1) } }, .b = &.{ R.one, R.one } };
    try std.testing.expectError(error.Overflow, rb.recover(g, large, &.{ 0, 1 }, 0, .{}));
    const product = rb.Problem{ .a = .{ .rows = 1, .cols = 1, .dense = &.{q(std.math.maxInt(i128), 1)} }, .b = &.{R.one} };
    try std.testing.expectError(error.Overflow, rb.project(g, product, &.{q(2, 1)}));
    try std.testing.expectError(error.DimensionMismatch, rb.fromF64(g, 1, 1, &.{}, &.{1}));
    try std.testing.expectError(error.UnrepresentableDyadic, rb.fromF64(g, 1, 1, &.{0x1p-127}, &.{1}));
}
fn oomRecover(a: std.mem.Allocator) !void {
    var p = try rb.fromF64(a, 4, 3, &.{ 1, 1, 2, 0, 9, -1, 3, 4, 5, 0, 2, 1 }, &.{ 1, 7, 9, 2 });
    defer p.deinit();
    var row = try rb.recover(a, p.problem, &.{ 0, 1, 5, 6 }, 0, .{});
    defer row.deinit();
    try std.testing.expect(try row.verify(p.problem, &.{ 0, 1, 5, 6 }));
    var projection = try rb.project(a, p.problem, row.lambda);
    defer projection.deinit();
    try std.testing.expect(try projection.verify(p.problem, row.lambda));
}
fn oomSingular(a: std.mem.Allocator) !void {
    const p = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ R.one, R.one, R.one, R.one } }, .b = &.{ R.one, R.one } };
    var row = rb.recover(a, p, &.{ 0, 1 }, 0, .{}) catch |err| {
        if (err == error.SingularBasis) return;
        return err;
    };
    defer row.deinit();
    return error.ExpectedSingularity;
}
test "exhaustive OOM exact dyadic input reduced recovery and projection" {
    try std.testing.checkAllAllocationFailures(g, oomRecover, .{});
}
test "exhaustive OOM singular recovery cleanup" {
    try std.testing.checkAllAllocationFailures(g, oomSingular, .{});
}
test "empty dimensions and zero projections have explicit behavior" {
    const p = rb.Problem{ .a = .{ .rows = 0, .cols = 2, .csr = .{ .ptr = &.{0}, .index = &.{}, .value = &.{} } }, .b = &.{} };
    var projection = try rb.project(g, p, &.{});
    defer projection.deinit();
    try std.testing.expect(try projection.verify(p, &.{}));
    try equal(projection.rhs, 0, 1);
    try std.testing.expectError(error.TargetNotBasic, rb.recover(g, p, &.{}, 0, .{}));
    const empty = rb.Problem{ .a = .{ .rows = 0, .cols = 0 }, .b = &.{} };
    try std.testing.expectError(error.InvalidTarget, rb.recover(g, empty, &.{}, 0, .{}));
}
fn oomSparse(a: std.mem.Allocator) !void {
    const p = rb.Problem{ .a = .{ .rows = 4, .cols = 3, .csr = .{ .ptr = &.{ 0, 3, 5, 5, 5 }, .index = &.{ 0, 1, 2, 1, 2 }, .value = &.{ R.one, R.one, q(2, 1), q(9, 1), q(-1, 1) } } }, .b = &.{ R.one, q(7, 1), R.one, R.one } };
    var row = try rb.recover(a, p, &.{ 0, 1, 5, 6 }, 0, .{});
    defer row.deinit();
    try std.testing.expect(try row.verify(p, &.{ 0, 1, 5, 6 }));
}
fn oomDomain(a: std.mem.Allocator) !void {
    var p = rb.fromF64(a, 1, 1, &.{0x1p-127}, &.{1}) catch |err| {
        if (err == error.UnrepresentableDyadic) return;
        return err;
    };
    defer p.deinit();
    return error.ExpectedDomainFailure;
}
fn oomOverflow(a: std.mem.Allocator) !void {
    const p = rb.Problem{ .a = .{ .rows = 2, .cols = 2, .dense = &.{ q(std.math.maxInt(i128), 1), R.one, R.one, q(-std.math.maxInt(i128), 1) } }, .b = &.{ R.one, R.one } };
    var row = rb.recover(a, p, &.{ 0, 1 }, 0, .{}) catch |err| {
        if (err == error.Overflow) return;
        return err;
    };
    defer row.deinit();
    return error.ExpectedOverflow;
}
test "exhaustive OOM CSR reduced-basis recovery" {
    try std.testing.checkAllAllocationFailures(g, oomSparse, .{});
}
test "exhaustive OOM exact-dyadic domain rejection cleanup" {
    try std.testing.checkAllAllocationFailures(g, oomDomain, .{});
}
test "exhaustive OOM arithmetic-overflow rejection cleanup" {
    try std.testing.checkAllAllocationFailures(g, oomOverflow, .{});
}
test "exhaustive small rational projections dense CSR versus i512 products" {
    for (0..5) |ai| for (0..5) |bi| for (0..5) |li| for (0..5) |ri| {
        const a = q(@as(i128, @intCast(ai)) - 2, 2);
        const b = q(@as(i128, @intCast(bi)) - 2, 2);
        const lambda = q(@as(i128, @intCast(li)) - 2, 3);
        const rhs = q(@as(i128, @intCast(ri)) - 2, 2);
        var index: [2]usize = undefined;
        var value: [2]R = undefined;
        var count: usize = 0;
        for ([_]R{ a, b }, 0..) |v, j| if (!v.isZero()) {
            index[count] = j;
            value[count] = v;
            count += 1;
        };
        const matrices = [_]rb.Matrix{ .{ .rows = 1, .cols = 2, .dense = &.{ a, b } }, .{ .rows = 1, .cols = 2, .csr = .{ .ptr = &.{ 0, count }, .index = index[0..count], .value = value[0..count] } } };
        for (matrices) |matrix| {
            const p = rb.Problem{ .a = matrix, .b = &.{rhs} };
            var result = try rb.project(g, p, &.{lambda});
            defer result.deinit();
            try equalWide(result.coefficients[0], mul(wide(a), wide(lambda)));
            try equalWide(result.coefficients[1], mul(wide(b), wide(lambda)));
            try equalWide(result.rhs, mul(wide(rhs), wide(lambda)));
            try std.testing.expect(try result.verify(p, &.{lambda}));
        }
    };
}
