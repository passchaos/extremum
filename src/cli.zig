const std = @import("std");
const ex = @import("extremum");
pub fn main(init: std.process.Init) !u8 {
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), init.io, &buffer);
    const out = &writer.interface;
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    const command = args.next() orelse {
        try out.writeAll("Usage: extremum --version | solve <file.mps|file.lp>\n");
        try out.flush();
        return 2;
    };
    if (std.mem.eql(u8, command, "--version")) {
        try out.print("extremum {s} (pure Zig 0.16.0, zero dependencies)\n", .{ex.version});
        try out.flush();
        return 0;
    }
    if (!std.mem.eql(u8, command, "solve")) return error.InvalidCommand;
    const path = args.next() orelse return error.MissingPath;
    if (args.next() != null) return error.ExtraArgument;
    const source = try std.Io.Dir.cwd().readFileAlloc(init.io, path, init.gpa, .limited(64 * 1024 * 1024));
    defer init.gpa.free(source);
    var m = try ex.mps.parse(init.gpa, source, std.fs.path.extension(path));
    defer m.deinit();
    const sign: f64 = if (m.objective_sense == .maximize) -1 else 1;
    var integer = false;
    for (m.variables.items) |v| if (v.kind != .continuous) {
        integer = true;
    };
    if (integer) {
        var s = try m.solveMilp(.{});
        defer s.deinit();
        try out.print("status={s} objective={d:.12} nodes={d} bound={d:.12}\n", .{ @tagName(s.status), sign * s.objective, s.nodes, sign * s.best_bound });
    } else {
        var s = try m.solveLp(.{});
        defer s.deinit();
        try out.print("status={s} objective={d:.12} iterations={d} certificate={s}\n", .{ @tagName(s.status), sign * s.objective, s.proof.iterations, if (s.verify(1e-7)) "verified" else "not-verified" });
        for (s.x, 0..) |v, i| try out.print("x[{d}]={d:.12}\n", .{ i, v });
    }
    try out.flush();
    return 0;
}
