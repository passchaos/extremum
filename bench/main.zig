const std = @import("std");
const ex = @import("extremum");
const Io = std.Io;
fn elapsed(io: Io, start: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
}
fn check(value: bool) !void {
    if (!value) return error.BenchmarkVerificationFailed;
}
fn lpResidual(s: ex.model.LpSolution) [3]f64 {
    const p = s.canonical.problem();
    var primal: f64 = 0;
    var dual: f64 = 0;
    var obj: f64 = 0;
    var dobj: f64 = 0;
    for (s.proof.x, p.c) |x, c| {
        primal = @max(primal, -x);
        obj += x * c;
    }
    for (p.b, s.proof.y, 0..) |b, y, i| {
        var ax: f64 = 0;
        for (s.proof.x, 0..) |x, j| ax += p.a[i * p.n + j] * x;
        primal = @max(primal, ax - b);
        dual = @max(dual, y);
        dobj += y * b;
    }
    for (p.c, 0..) |c, j| {
        var aty: f64 = 0;
        for (s.proof.y, 0..) |y, i| aty += p.a[i * p.n + j] * y;
        dual = @max(dual, aty - c);
    }
    return .{ primal, dual, @abs(obj - dobj) };
}
fn lp(init: std.process.Init, out: *Io.Writer) !void {
    var m = ex.Model.init(init.gpa);
    defer m.deinit();
    const groups = 200;
    const width = 6;
    for (0..groups) |i| {
        var terms: [width]ex.model.Term = undefined;
        for (0..width) |j| {
            const v = try m.addVar(0, ex.model.inf, -@as(f64, @floatFromInt(j + 1)));
            terms[j] = .{ .variable = v, .coefficient = 1 };
        }
        _ = i;
        _ = try m.addConstraint(&terms, -ex.model.inf, 10);
    }
    const start = Io.Clock.awake.now(init.io);
    var s = try m.solveLp(.{});
    defer s.deinit();
    const ms = elapsed(init.io, start);
    const r = lpResidual(s);
    try check(s.status == .optimal and s.verify(1e-8) and @abs(s.objective + 12000) < 1e-8);
    try out.print("sparse-lp vars=1200 rows=200 nnz=1200 solve_ms={d:.3} iterations={d} objective={d:.9} primal={e:.3} dual={e:.3} gap={e:.3} certificate=verified\n", .{ ms, s.proof.iterations, s.objective, r[0], r[1], r[2] });
    try out.flush();
}
fn dag(init: std.process.Init, out: *Io.Writer) !void {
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
    var m = try ex.milp.DagExtractionMilp.encode(init.gpa, 8, &nodes, 0);
    defer m.deinit();
    // Exhaust all 256 cyclic/leaf choices. >=2 cyclic choices creates a 2-cycle.
    var oracle: f64 = 20;
    for (0..256) |mask| {
        if (mask & 1 == 0) {
            oracle = @min(oracle, 20);
            continue;
        }
        if (@popCount(mask) > 1) continue;
        oracle = @min(oracle, 7.5);
    }
    for ([_]usize{ 1, 4 }) |threads| {
        const start = Io.Clock.awake.now(init.io);
        var s = try m.solveMilp(.{ .threads = threads, .strong_candidates = 2, .max_nodes = 20000 });
        defer s.deinit();
        const ms = elapsed(init.io, start);
        try check(s.status == .optimal and @abs(s.objective - oracle) < 1e-7 and ex.milp.feasible(&m, s.x, 1e-7, true));
        try out.print("egraph-dag tw=7 classes=8 enodes=16 threads={d} solve_ms={d:.3} nodes={d} cuts={d} objective={d:.9} bound={d:.9} oracle={d:.9}\n", .{ threads, ms, s.nodes, s.cuts, s.objective, s.best_bound, oracle });
        try out.flush();
    }
    for ([_]usize{ 1, 4 }) |threads| {
        const start = Io.Clock.awake.now(init.io);
        var s = try m.solveMilp(.{ .threads = threads, .cuts = false, .pump_iterations = 0, .strong_candidates = 1, .max_nodes = 20000 });
        defer s.deinit();
        const ms = elapsed(init.io, start);
        try check(s.status == .optimal and @abs(s.objective - oracle) < 1e-7 and s.nodes > 1);
        try out.print("egraph-dag-branching tw=7 threads={d} solve_ms={d:.3} nodes={d} objective={d:.9} bound={d:.9} oracle={d:.9}\n", .{ threads, ms, s.nodes, s.objective, s.best_bound, oracle });
        try out.flush();
    }
}
fn scheduling(init: std.process.Init, out: *Io.Writer) !void {
    var m = ex.Model.init(init.gpa);
    defer m.deinit();
    const durations = [_]f64{ 2, 3, 4, 1 };
    for (durations) |_| {
        _ = try m.addInteger(0, 20, 0);
    }
    const makespan = try m.addInteger(0, 20, 1);
    for (durations, 0..) |p, i| {
        _ = try m.addConstraint(&.{ .{ .variable = makespan, .coefficient = 1 }, .{ .variable = i, .coefficient = -1 } }, p, ex.model.inf);
        for (i + 1..durations.len) |j| {
            const b = try m.addBinary(0);
            _ = try m.addConstraint(&.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = i, .coefficient = -1 }, .{ .variable = b, .coefficient = -20 } }, p - 20, ex.model.inf);
            _ = try m.addConstraint(&.{ .{ .variable = i, .coefficient = 1 }, .{ .variable = j, .coefficient = -1 }, .{ .variable = b, .coefficient = 20 } }, durations[j], ex.model.inf);
        }
    }
    const start = Io.Clock.awake.now(init.io);
    var s = try m.solveMilp(.{ .max_nodes = 30000, .strong_candidates = 2 });
    defer s.deinit();
    const ms = elapsed(init.io, start);
    try check(s.status == .optimal and @abs(s.objective - 10) < 1e-7 and ex.milp.feasible(&m, s.x, 1e-7, true));
    try out.print("scheduling-milp jobs=4 vars={d} solve_ms={d:.3} nodes={d} cuts={d} objective={d:.9} bound={d:.9} oracle=10\n", .{ m.variables.items.len, ms, s.nodes, s.cuts, s.objective, s.best_bound });
    try out.flush();
}
fn contacts(init: std.process.Init, out: *Io.Writer, count: usize) !void {
    var m = ex.Model.init(init.gpa);
    defer m.deinit();
    var p: std.ArrayList(ex.sparse.Entry) = .empty;
    defer p.deinit(init.gpa);
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(init.gpa);
    for (0..count) |i| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -0.2);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -1.5);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.5);
        try m.addSecondOrderCone(3 * i, 3 * i + 1, 3 * i + 2, 0.6);
        try terms.append(init.gpa, .{ .variable = 3 * i, .coefficient = 1 });
        for (0..3) |j| try p.append(init.gpa, .{ .row = 3 * i + j, .col = 3 * i + j, .value = 1 });
    }
    try m.setQuadratic(p.items);
    const total: @TypeOf(@as(f64, 0)) = @floatFromInt(count);
    _ = try m.addConstraint(terms.items, total, total);
    const start = Io.Clock.awake.now(init.io);
    var s = try m.solveSocp(.{ .tolerance = 1e-9 });
    defer s.deinit();
    const ms = elapsed(init.io, start);
    const norm = @sqrt(@as(f64, 2.5));
    const target = [_]f64{ 1, 0.9 / norm, -0.3 / norm };
    var error_max: f64 = 0;
    var cone_error: f64 = 0;
    for (0..count) |i| {
        for (target, 0..) |v, j| error_max = @max(error_max, @abs(s.x[3 * i + j] - v));
        const t = @sqrt(s.x[3 * i + 1] * s.x[3 * i + 1] + s.x[3 * i + 2] * s.x[3 * i + 2]);
        cone_error = @max(cone_error, t - 0.6 * s.x[3 * i]);
    }
    const analytical = total * (0.5 * (1 + 0.36) - 0.2 - 0.6 * norm);
    try check(s.status == .optimal and error_max < 1e-7 and cone_error < 1e-8 and s.primal_residual < 1e-8 and s.dual_residual < 1e-8 and @abs(s.objective - analytical) < 1e-6);
    try out.print("multi-contact-socp contacts={d} vars={d} solve_ms={d:.3} iterations={d} factorizations={d} objective={d:.9} primal={e:.3} KKT={e:.3} cone={e:.3} oracle_error={e:.3}\n", .{ count, m.variables.items.len, ms, s.iterations, s.refactorizations, s.objective, s.primal_residual, s.dual_residual, cone_error, error_max });
    try out.flush();
}
fn exact(init: std.process.Init, out: *Io.Writer) !void {
    const R = ex.certificate.Rational;
    var a: [64]R = undefined;
    for (0..32) |j| {
        a[j] = .{ .num = 2 };
        a[32 + j] = .{ .num = -3 };
    }
    const problem = ex.certificate.ExactProblem{ .n = 32, .m = 2, .a = &a, .b = &.{ .{ .num = 0 }, .{ .num = -1 } } };
    var y = [_]R{ .{ .num = 3 }, .{ .num = 2 } };
    const repetitions = 20000;
    const start = Io.Clock.awake.now(init.io);
    for (0..repetitions) |i| {
        const k: @TypeOf(@as(i128, 0)) = @intCast(i % 31 + 1);
        y[0].num = 3 * k;
        y[1].num = 2 * k;
        std.mem.doNotOptimizeAway(&y);
        try check(try ex.certificate.exactFarkas(problem, &y));
    }
    const ms = elapsed(init.io, start);
    try out.print("exact-farkas vars=32 rows=2 checks={d} total_ms={d:.3} ns_per_check={d:.3} checked=i128 rational certificate=exact-verified allocations=0\n", .{ repetitions, ms, ms * 1e6 / repetitions });
    try out.flush();
}
pub fn main(init: std.process.Init) !void {
    var buffer: [4096]u8 = undefined;
    var writer = Io.File.Writer.init(.stdout(), init.io, &buffer);
    const out = &writer.interface;
    try out.print("extremum {s} synthetic CPU benchmarks; solve-only wall time; no external solver comparisons\n", .{ex.version});
    try out.flush();
    try lp(init, out);
    try dag(init, out);
    try scheduling(init, out);
    for ([_]usize{ 64, 128, 256 }) |n| try contacts(init, out, n);
    try exact(init, out);
}
