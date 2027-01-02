//! Identical cross-version ReleaseFast harness: compile this file against the
//! frozen v0.2.5 or live v0.2.6 module, then alternate binaries five times per case.
//! Build/model construction and the external verifier are outside solve timing.
const std = @import("std");
const ex = @import("extremum");
const v026 = @import("v026.zig");
const v025 = @import("v025.zig");

fn ms(a: std.Io.Timestamp, b: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(a.durationTo(b).nanoseconds)) / 1e6;
}

fn lp(io: std.Io, out: *std.Io.Writer, m: *const ex.Model, name: []const u8) !void {
    var st = ex.dual_simplex.Stats{};
    const t0 = std.Io.Clock.awake.now(io);
    var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
        .tolerance = 1e-7,
        .dual_tolerance = 1e-7,
        .use_bfrt = true,
        .use_hyper_sparse = true,
        .use_forrest_tomlin = true,
        .allow_cold_fallback = false,
    }, &st);
    const t1 = std.Io.Clock.awake.now(io);
    defer sol.deinit();
    const v0 = std.Io.Clock.awake.now(io);
    if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UnverifiedLp;
    const v1 = std.Io.Clock.awake.now(io);
    const pure: usize = if (@hasField(ex.dual_simplex.Stats, "bfrt_pure_flips")) st.bfrt_pure_flips else 0;
    try out.print("{{\"case\":\"{s}\",\"version\":\"{s}\",\"solve_ms\":{d:.6},\"external_verify_ms\":{d:.6},\"obj_bits\":\"{x:0>16}\",\"pivots\":{d},\"flips\":{d},\"pure\":{d},\"lu\":{d},\"verified\":true}}\n", .{
        name, ex.version, ms(t0, t1), ms(v0, v1), @as(u64, @bitCast(sol.objective)), st.phase2_pivots, st.bfrt_flips, pure, st.lu_factorizations,
    });
}

fn milp(io: std.Io, out: *std.Io.Writer, m: *const ex.Model, name: []const u8, combinatorial: bool) !void {
    var options = ex.milp.Options{ .cuts = false, .branching = .pseudocost, .use_sparse_dual_reopt = true };
    if (combinatorial) {
        if (@hasField(ex.milp.Options, "exact_zero_half_cuts")) {
            options.exact_zero_half_cuts = true;
            options.exact_zero_half_cuts_max_rounds = 2;
            options.exact_zero_half_cuts_options.max_cuts_per_round = 16;
        } else {
            options.exact_aggr_cuts = true;
            options.exact_aggr_cuts_max_rounds = 2;
        }
    } else {
        options.use_barrier_crossover_root = true;
    }
    const t0 = std.Io.Clock.awake.now(io);
    var sol = try ex.milp.solve(m, options);
    const t1 = std.Io.Clock.awake.now(io);
    defer sol.deinit();
    if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0, true)) return error.UnverifiedMilp;
    const zh: usize = if (@hasField(ex.milp.Solution, "exact_zero_half_cuts_stats")) sol.exact_zero_half_cuts_stats.admitted else 0;
    try out.print("{{\"case\":\"{s}\",\"version\":\"{s}\",\"solve_ms\":{d:.6},\"obj_bits\":\"{x:0>16}\",\"nodes\":{d},\"aggr\":{d},\"zero_half\":{d},\"warm\":{d},\"verified\":true}}\n", .{
        name, ex.version, ms(t0, t1), @as(u64, @bitCast(sol.objective)), sol.nodes, sol.exact_aggr_cuts_stats.admitted, zh, sol.dual_reopt_stats.warm_starts,
    });
}

pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    const name = args.next() orelse return error.MissingCase;
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buffer);
    const out = &writer.interface;
    inline for (.{ 256, 512, 1024, 2048 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("BoxedSparseLP{d}", .{n}))) {
            var m = try v026.buildBoxedSparseLp(init.gpa, n);
            defer m.deinit();
            try lp(init.io, out, &m, name);
            try out.flush();
            return;
        }
    }
    inline for (.{ 512, 1024 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("DegenerateBoxedLP{d}", .{n}))) {
            var m = try v026.buildDegenerateBoxedLp(init.gpa, n);
            defer m.deinit();
            try lp(init.io, out, &m, name);
            try out.flush();
            return;
        }
    }
    inline for (.{ 1024, 2048 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("SparseLP{d}", .{n}))) {
            var m = try v025.buildSparseLp(init.gpa, n);
            defer m.deinit();
            try lp(init.io, out, &m, name);
            try out.flush();
            return;
        }
    }
    inline for (.{ 80, 160, 256 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("SparseMILP{d}", .{n}))) {
            var m = try v025.buildSparseMilp(init.gpa, n, 12);
            defer m.deinit();
            try milp(init.io, out, &m, name, false);
            try out.flush();
            return;
        }
    }
    inline for (.{ 4, 6, 8 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("OddCyclePackMILP{d}", .{n}))) {
            var m = try v026.buildOddCyclePackMilp(init.gpa, n);
            defer m.deinit();
            try milp(init.io, out, &m, name, true);
            try out.flush();
            return;
        }
    }
    inline for (.{ 4, 5, 6 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("BlossomMatchMILP{d}", .{n}))) {
            var m = try v026.buildBlossomMatchMilp(init.gpa, n);
            defer m.deinit();
            try milp(init.io, out, &m, name, true);
            try out.flush();
            return;
        }
    }
    inline for (.{ 3, 4, 5 }) |n| {
        if (std.mem.eql(u8, name, std.fmt.comptimePrint("Routing2MatchMILP{d}", .{n}))) {
            var m = try v026.buildRouting2MatchMilp(init.gpa, n);
            defer m.deinit();
            try milp(init.io, out, &m, name, true);
            try out.flush();
            return;
        }
    }
    return error.UnknownCase;
}
