//! Ordinary public module consumer: exact row identity, not a MILP certificate.
const std = @import("std");
const ex = @import("extremum");
const rb = ex.rational_basis;

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    var source = try rb.fromF64(allocator, 2, 3, &.{ 1, 1, 3, 0, 9, 8 }, &.{ 1, 7 });
    defer source.deinit();
    const basis = [_]usize{ 0, 1 };
    var row = try rb.recover(allocator, source.problem, &basis, 0, .{});
    defer row.deinit();
    if (!try row.verify(source.problem, &basis)) return error.InvalidRowIdentity;
    if (!try row.lambda[0].eql(rb.Rational.one)) return error.UnexpectedMultiplier;
    if (!try row.lambda[1].eql(try rb.Rational.init(-1, 9))) return error.UnexpectedMultiplier;
    if (!try row.projection.rhs.eql(try rb.Rational.init(2, 9))) return error.UnexpectedRhs;
    if (!try row.projection.coefficients[2].eql(try rb.Rational.init(19, 9))) return error.UnexpectedCoefficient;
    const bounds = try row.projection.rhs.bounds();
    if (bounds.lower >= bounds.upper) return error.ExpectedOutwardEnclosure;
    if (row.projection.rhs.toF64Exact()) |_| {
        return error.ExpectedInexactConversion;
    } else |err| {
        if (err != error.InexactConversion) return err;
    }
    std.debug.print("extremum {s}: public exact-row identity verified; rhs={d}/{d}, coefficient={d}/{d}, workspace={d}B\n", .{ ex.version, row.projection.rhs.num, row.projection.rhs.den, row.projection.coefficients[2].num, row.projection.coefficients[2].den, row.reduced_workspace_bytes });
}
