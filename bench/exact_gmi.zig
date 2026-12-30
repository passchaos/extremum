//! Three paired corrective-baseline/opt-in K8 runs; source stays frozen per run.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const Tracker = struct {
    child: A,
    live: std.atomic.Value(usize) = .init(0),
    peak: std.atomic.Value(usize) = .init(0),
    fn account(t: *Tracker, old: usize, new: usize) void {
        if (new < old) {
            _ = t.live.fetchSub(old - new, .monotonic);
            return;
        }
        const current = t.live.fetchAdd(new - old, .monotonic) + new - old;
        var peak = t.peak.load(.monotonic);
        while (current > peak) {
            if (t.peak.cmpxchgWeak(peak, current, .monotonic, .monotonic)) |p| peak = p else break;
        }
    }
    fn allocator(t: *Tracker) A {
        return .{ .ptr = t, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ptr: *anyopaque, len: usize, align_: std.mem.Alignment, ra: usize) ?[*]u8 {
        const t: *Tracker = @ptrCast(@alignCast(ptr));
        const p = t.child.rawAlloc(len, align_, ra) orelse return null;
        t.account(0, len);
        return p;
    }
    fn resize(ptr: *anyopaque, buf: []u8, align_: std.mem.Alignment, len: usize, ra: usize) bool {
        const t: *Tracker = @ptrCast(@alignCast(ptr));
        if (!t.child.rawResize(buf, align_, len, ra)) return false;
        t.account(buf.len, len);
        return true;
    }
    fn remap(ptr: *anyopaque, buf: []u8, align_: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        const t: *Tracker = @ptrCast(@alignCast(ptr));
        const p = t.child.rawRemap(buf, align_, len, ra) orelse return null;
        t.account(buf.len, len);
        return p;
    }
    fn free(ptr: *anyopaque, buf: []u8, align_: std.mem.Alignment, ra: usize) void {
        const t: *Tracker = @ptrCast(@alignCast(ptr));
        t.child.rawFree(buf, align_, ra);
        t.account(buf.len, 0);
    }
};
const Clock = struct {
    io: std.Io,
    origin: std.Io.Timestamp,
    fn now(ptr: *anyopaque) i128 {
        const c: *Clock = @ptrCast(@alignCast(ptr));
        return c.origin.durationTo(std.Io.Clock.awake.now(c.io)).nanoseconds;
    }
};
fn k8(g: A) !ex.Model {
    const N = ex.milp.DagExtractionMilp.Enode;
    var nodes: [16]N = undefined;
    var children: [8][7]usize = undefined;
    for (0..8) |c| {
        var k: usize = 0;
        for (0..8) |d| if (c != d) {
            children[c][k] = d;
            k += 1;
        };
        nodes[2 * c] = .{ .eclass = c, .children = &.{}, .cost = if (c == 0) 20 else 1 };
        nodes[2 * c + 1] = .{ .eclass = c, .children = &children[c], .cost = 0.5 };
    }
    return ex.milp.DagExtractionMilp.encode(g, 8, &nodes, 0);
}
fn rss(init: std.process.Init) ![2]usize {
    const file = try std.Io.Dir.cwd().openFile(init.io, "/proc/self/status", .{});
    defer file.close(init.io);
    var buffer: [4096]u8 = undefined;
    var reader = file.readerStreaming(init.io, &buffer);
    const text = try reader.interface.allocRemaining(init.gpa, .limited(64 * 1024));
    defer init.gpa.free(text);
    var values = [_]usize{ 0, 0 };
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var which: ?usize = null;
        if (std.mem.startsWith(u8, line, "VmRSS:")) which = 0 else if (std.mem.startsWith(u8, line, "VmHWM:")) which = 1;
        if (which) |i| {
            var words = std.mem.tokenizeAny(u8, line, " \t");
            _ = words.next();
            values[i] = try std.fmt.parseInt(usize, words.next().?, 10);
        }
    }
    if (values[0] == 0 or values[1] == 0) return error.RssUnavailable;
    return values;
}
const Measurement = struct { ms: f64, nodes: usize, cuts: usize, peak: usize, extra: usize };
fn solveOptions(threads: usize, exact: bool, clock: *Clock) ex.milp.Options {
    if (@hasField(ex.milp.Options, "exact_gmi")) return .{ .threads = threads, .strong_candidates = 2, .max_nodes = 20000, .exact_gmi = exact, .exact_gmi_options = .{ .clock = .{ .context = clock, .now = Clock.now } } };
    return .{ .threads = threads, .strong_candidates = 2, .max_nodes = 20000 };
}
fn run(init: std.process.Init, out: *std.Io.Writer, pair: usize, threads: usize, exact: bool) !Measurement {
    var tracker = Tracker{ .child = init.gpa };
    var m = try k8(tracker.allocator());
    defer m.deinit();
    const base = tracker.live.load(.monotonic);
    tracker.peak.store(base, .monotonic);
    var clock = Clock{ .io = init.io, .origin = std.Io.Clock.awake.now(init.io) };
    const start = clock.origin;
    if (exact and !@hasField(ex.milp.Options, "exact_gmi")) return error.ExactNotAvailable;
    var s = try m.solveMilp(solveOptions(threads, exact, &clock));
    var owns_solution = true;
    defer if (owns_solution) s.deinit();
    const ms = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds)) / 1e6;
    if (s.status != .optimal or s.objective != 7.5 or !std.math.isFinite(s.best_bound) or @abs(s.best_bound - 7.5) > 1e-7 or !ex.milp.feasible(&m, s.x, 0, true)) return error.OracleMismatch;
    const admitted = if (@hasField(ex.milp.Solution, "exact_gmi_stats")) s.exact_gmi_stats.admitted else 0;
    if (exact and (admitted == 0 or s.nodes >= 91)) return error.NoExactEfficacy;
    if (!exact and (admitted != 0 or s.nodes != 91 or s.cuts != 0)) return error.BaselineChanged;
    const peak = tracker.peak.load(.monotonic);
    const memory = try rss(init);
    try out.print("pair={d} threads={d} exact={} ms={d:.3} nodes={d} cuts={d} admitted_exact={d} objective={d:.9} bound={d:.9} oracle=7.5 heap_peak_bytes={d} solve_extra_peak_bytes={d} rss_kib={d} process_hwm_kib={d}\n", .{ pair, threads, exact, ms, s.nodes, s.cuts, admitted, s.objective, s.best_bound, peak, peak - base, memory[0], memory[1] });
    if (@hasField(ex.milp.Solution, "exact_gmi_stats")) {
        const e = s.exact_gmi_stats;
        if (exact) try out.print("  proof attempted={d} recovered={d} compiled={d} integer_point={d} integer_rhs={d} no_violation={d} reject_source={d} reject_basis={d} reject_domain={d} reject_float={d} structural_max={d} numerator_bits={d} denominator_bits={d} scale_bits={d} payload_upper_bound_bytes={d} context_ms={d:.3} recovery_ms={d:.3} derive_and_internal_verify_ms={d:.3} admission_verify_ms={d:.3}\n", .{ e.attempted, e.recovered, e.compiled, e.integer_point, e.integer_rhs, e.no_violation, e.rejected_source, e.rejected_basis, e.rejected_domain, e.rejected_float, e.max_structural, e.max_num_bits, e.max_den_bits, e.max_scale_bits, e.peak_payload_bytes, @as(f64, @floatFromInt(e.context_ns)) / 1e6, @as(f64, @floatFromInt(e.recovery_ns)) / 1e6, @as(f64, @floatFromInt(e.derive_ns)) / 1e6, @as(f64, @floatFromInt(e.verify_ns)) / 1e6 });
    }
    try out.flush();
    const result = Measurement{ .ms = ms, .nodes = s.nodes, .cuts = s.cuts, .peak = peak, .extra = peak - base };
    s.deinit();
    owns_solution = false;
    if (tracker.live.load(.monotonic) != base) return error.MemoryLeak;
    return result;
}
pub fn main(init: std.process.Init) !void {
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), init.io, &buffer);
    const out = &writer.interface;
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    if (args.next()) |mode| {
        const exact_mode = std.mem.eql(u8, mode, "exact");
        if (!exact_mode and !std.mem.eql(u8, mode, "baseline")) return error.InvalidMode;
        const threads = if (args.next()) |value| try std.fmt.parseInt(usize, value, 10) else 1;
        const pair = if (args.next()) |value| try std.fmt.parseInt(usize, value, 10) else 1;
        if (args.next() != null) return error.ExtraArgument;
        _ = try run(init, out, pair, threads, exact_mode);
        return;
    }
    try out.print("extremum {s} opt-in exact root GMI; 3 paired runs; CPU only; heap peaks are counted live requested bytes; RSS/HWM are process-wide Linux readings\n", .{ex.version});
    try out.flush();
    var baseline: [2][3]Measurement = undefined;
    var exact: [2][3]Measurement = undefined;
    for (0..3) |pair| for ([_]usize{ 1, 4 }, 0..) |threads, i| {
        if (pair % 2 == 0) {
            baseline[i][pair] = try run(init, out, pair + 1, threads, false);
            exact[i][pair] = try run(init, out, pair + 1, threads, true);
        } else {
            exact[i][pair] = try run(init, out, pair + 1, threads, true);
            baseline[i][pair] = try run(init, out, pair + 1, threads, false);
        }
        if (exact[i][pair].nodes != exact[0][pair].nodes or exact[i][pair].cuts != exact[0][pair].cuts) return error.ParallelParity;
    };
    for ([_]usize{ 1, 4 }, 0..) |threads, i| {
        var b = [_]f64{ baseline[i][0].ms, baseline[i][1].ms, baseline[i][2].ms };
        var e = [_]f64{ exact[i][0].ms, exact[i][1].ms, exact[i][2].ms };
        std.mem.sort(f64, &b, {}, std.sort.asc(f64));
        std.mem.sort(f64, &e, {}, std.sort.asc(f64));
        try out.print("summary threads={d} baseline_p50_ms={d:.3} baseline_max_ms={d:.3} exact_p50_ms={d:.3} exact_max_ms={d:.3} median_speedup={d:.2} baseline_nodes=91 exact_nodes={d}\n", .{ threads, b[1], b[2], e[1], e[2], b[1] / e[1], exact[i][0].nodes });
    }
    try out.flush();
}
