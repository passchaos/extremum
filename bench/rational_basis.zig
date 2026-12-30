//! Isolated next-milestone benchmark; not part of the current solver build.
const std = @import("std");
const rb = @import("rational_basis");
const R = rb.Rational;
fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}
fn profile(init: std.process.Init, out: *std.Io.Writer, m: usize, r: usize, repetitions: usize) !void {
    const g = init.gpa;
    const n = r + 2;
    const ptr = try g.alloc(usize, m + 1);
    defer g.free(ptr);
    var index: std.ArrayList(usize) = .empty;
    defer index.deinit(g);
    var values: std.ArrayList(R) = .empty;
    defer values.deinit(g);
    const rhs = try g.alloc(R, m);
    defer g.free(rhs);
    const basis = try g.alloc(usize, m);
    defer g.free(basis);
    ptr[0] = 0;
    for (0..m) |i| {
        if (i < r) {
            try index.append(g, i);
            try values.append(g, q(if (i == 0) 1 else 9, 1));
            if (i + 1 < r) {
                try index.append(g, i + 1);
                try values.append(g, R.one);
            }
        }
        try index.append(g, r);
        try values.append(g, q(@as(i128, @intCast(i % 3)) + 1, 1));
        if (i % 2 != 0) {
            try index.append(g, r + 1);
            try values.append(g, R.one);
        }
        ptr[i + 1] = index.items.len;
        rhs[i] = q(@as(i128, @intCast(i)) + 1, 1);
        basis[i] = if (i < r) i else n + i;
    }
    const p = rb.Problem{ .a = .{ .rows = m, .cols = n, .csr = .{ .ptr = ptr, .index = index.items, .value = values.items } }, .b = rhs };
    const start = std.Io.Clock.awake.now(init.io);
    var workspace: usize = 0;
    var result_bytes: usize = 0;
    for (0..repetitions) |_| {
        var row = try rb.recover(g, p, basis, 0, .{});
        defer row.deinit();
        if (!try row.verify(p, basis)) return error.UnverifiedRow;
        var denominator: i128 = 1;
        for (0..r) |i| {
            if (!try row.lambda[i].eql(q(if (i % 2 == 0) 1 else -1, denominator))) return error.OracleMismatch;
            if (i + 1 < r) denominator = try std.math.mul(i128, denominator, 9);
        }
        workspace = row.reduced_workspace_bytes;
        result_bytes = row.lambda.len * @sizeOf(R) + row.projection.coefficients.len * @sizeOf(R) + (row.support.len + row.basis_inverse.len) * @sizeOf(usize);
        std.mem.doNotOptimizeAway(row.projection.rhs);
    }
    const ms = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e6;
    try out.print("rational-basis rows={d} structural={d} columns={d} input_nnz={d} repetitions={d} total_ms={d:.3} us_per_row={d:.3} reduced_workspace_bytes={d} retained_result_bytes={d} full_augmented_basis_bytes={d} proof=exact-verified oracle=lambda_i=(-1)^i/9^i\n", .{ m, r, n, index.items.len, repetitions, ms, ms * 1000 / @as(f64, @floatFromInt(repetitions)), workspace, result_bytes, m * (m + 1) * @sizeOf(R) });
    try out.flush();
}
pub fn main(init: std.process.Init) !void {
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), init.io, &buffer);
    const out = &writer.interface;
    try out.writeAll("Isolated checked-i128 rational basis recovery, CPU only; no MILP integration\n");
    try profile(init, out, 128, 2, 1000);
    try profile(init, out, 256, 8, 200);
    try profile(init, out, 512, 16, 50);
    try profile(init, out, 512, 32, 5);
    var failed = false;
    profile(init, out, 64, 42, 1) catch |err| {
        if (err != error.Overflow) return err;
        failed = true;
    };
    if (!failed) return error.ExpectedOverflow;
    try out.writeAll("rational-basis structural=42 denominator-growth=Overflow no-approximate-row-returned\n");
    const p = rb.Problem{ .a = .{ .rows = 1, .cols = 1, .dense = &.{q(9, 1)} }, .b = &.{q(7, 1)} };
    var row = try rb.recover(init.gpa, p, &.{0}, 0, .{});
    defer row.deinit();
    const bounds = try row.lambda[0].bounds();
    try out.print("denominator-nine lambda=1/9 lower={d:.17} upper={d:.17} exact_f64_conversion=rejects-non-dyadic\n", .{ bounds.lower, bounds.upper });
    try out.flush();
}
