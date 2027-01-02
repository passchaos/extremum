const std = @import("std");
const ex = @import("root.zig");
const g = std.testing.allocator;

test "exact_lns improves suboptimal incumbent via RINS/DINS/local-branching with zero-tolerance PrimalProof" {
    // 18-binary + 2-continuous mixed-integer facility/knapsack problem:
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..18) |j| {
        const cost: f64 = -@as(f64, @floatFromInt((j * 5 + 3) % 13 + 2));
        _ = try m.addBinary(cost);
    }
    const c0 = try m.addVar(0, 10, -0.5);
    const c1 = try m.addVar(0, 10, 0.25);

    // Knapsack capacity row:
    var cap_terms: [18]ex.model.Term = undefined;
    for (0..18) |j| {
        cap_terms[j] = .{ .variable = j, .coefficient = @floatFromInt((j % 4) + 2) };
    }
    _ = try m.addConstraint(&cap_terms, -ex.model.inf, 22);

    // Continuous linking row `c0 - 3 x_0 - 2 x_1 <= 1.5` and `c0 + c1 <= 8`:
    _ = try m.addConstraint(&.{
        .{ .variable = c0, .coefficient = 1.0 },
        .{ .variable = 0, .coefficient = -3.0 },
        .{ .variable = 1, .coefficient = -2.0 },
    }, -ex.model.inf, 1.5);
    _ = try m.addConstraint(&.{
        .{ .variable = c0, .coefficient = 1.0 },
        .{ .variable = c1, .coefficient = 1.0 },
    }, -ex.model.inf, 8.0);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    try std.testing.expectEqual(ex.simplex.Status.optimal, lp.status);

    // Trivial feasible suboptimal incumbent `x = 0` (objective = 0):
    var inc = [_]f64{0} ** 20;
    var base_p = try ex.exact_heuristic.certifyPrimalPoint(g, &m, &inc, .{}, null);
    defer base_p.deinit();
    try std.testing.expectEqual(@as(i128, 0), base_p.exact_objective.num);

    var stats = ex.exact_lns.Stats{};
    const maybe_res = try ex.exact_lns.search(g, &m, &m, &lp, &inc, lp.x, .{}, &stats);
    try std.testing.expect(maybe_res != null);
    var res = maybe_res.?;
    defer res.deinit();

    try std.testing.expect(res.matches(&m));
    try std.testing.expect(try res.verify(&m));
    try std.testing.expect(res.proof.objective < -10.0);
    try std.testing.expectEqual(@as(usize, 1), stats.certified);
}

test "exact_lns rejects 1-ULP infeasible incumbent and NaN/Inf inputs cleanly" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-3);
    _ = try m.addVar(0, 1, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 1.0);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    // 1-ULP row violation on `incumbent_x`:
    const bad_inc = [_]f64{ 1.0, std.math.floatEps(f64) };
    try std.testing.expectError(error.InvalidCandidate, ex.exact_lns.searchModel(g, &m, &lp, &bad_inc, .{}, null));

    // NaN in `root_lp_x`:
    const ok_inc = [_]f64{ 1.0, 0.0 };
    const nan_root = [_]f64{ std.math.nan(f64), 0.0 };
    try std.testing.expectError(error.InvalidSourceLp, ex.exact_lns.search(g, &m, &m, &lp, &ok_inc, &nan_root, .{}, null));
}

test "exact_lns Clock.now source-mutation rejection" {
    const MutCtx = struct {
        target: *ex.Model,
        ticks: usize = 0,
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (self.ticks == 2) {
                self.target.variables.items[0].cost = -99.0;
            }
            return @intCast(self.ticks * 1000);
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(-3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 1.0);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const inc = [_]f64{ 0.0, 0.0 };
    var ctx = MutCtx{ .target = &m };
    try std.testing.expectError(error.SourceMutated, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{
        .clock = .{ .context = &ctx, .now = MutCtx.now },
    }, null));
}

test "milp exact_rins_dins solves min and max with 1T == 4T determinism" {
    for ([_]ex.model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = ex.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        for (0..14) |j| {
            _ = try m.addBinary(-@as(f64, @floatFromInt((j * 3 + 2) % 9 + 1)));
        }
        var terms: [14]ex.model.Term = undefined;
        for (0..14) |j| terms[j] = .{ .variable = j, .coefficient = @floatFromInt((j % 5) + 2) };
        _ = try m.addConstraint(&terms, -ex.model.inf, 19);

        var s_def = try m.solveMilp(.{ .threads = 1 });
        defer s_def.deinit();
        var s_1t = try m.solveMilp(.{ .threads = 1, .exact_rins_dins = true, .exact_rc_fix = true, .exact_dual_bound = true });
        defer s_1t.deinit();
        var s_4t = try m.solveMilp(.{ .threads = 4, .exact_rins_dins = true, .exact_rc_fix = true, .exact_dual_bound = true });
        defer s_4t.deinit();

        try std.testing.expectEqual(ex.milp.Status.optimal, s_def.status);
        try std.testing.expectEqual(ex.milp.Status.optimal, s_1t.status);
        try std.testing.expectEqual(ex.milp.Status.optimal, s_4t.status);
        try std.testing.expectEqual(s_def.objective, s_1t.objective);
        try std.testing.expectEqual(@as(u64, @bitCast(s_1t.objective)), @as(u64, @bitCast(s_4t.objective)));
        try std.testing.expectEqual(s_1t.nodes, s_4t.nodes);
        for (s_1t.x, s_4t.x) |a, b| {
            try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
        }
    }
}

fn oomExactLnsSubMip(a: std.mem.Allocator) !void {
    // Compact 3-variable model exercising RINS, DINS, Local-Branching, and Guided Diving under exhaustive OOM!
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addVar(0, 2, -0.5);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2 },
        .{ .variable = 1, .coefficient = 2 },
    }, -ex.model.inf, 2.5);
    _ = try m.addConstraint(&.{
        .{ .variable = 2, .coefficient = 1 },
        .{ .variable = 0, .coefficient = -1 },
    }, -ex.model.inf, 0.5);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const inc = [_]f64{ 0, 1, 0 };
    var maybe_res = try ex.exact_lns.search(a, &m, &m, &lp, &inc, lp.x, .{
        .rins_max_nodes = 4,
        .dins_max_nodes = 4,
        .local_branching_max_nodes = 4,
        .max_dive_steps = 3,
    }, null);
    if (maybe_res) |*r| {
        defer r.deinit();
        try std.testing.expect(try r.verify(&m));
    }
}

fn oomExactLns65(a: std.mem.Allocator) !void {
    // `n = 65` exercises heap ownership in search/construction under exhaustive OOM injection
    // (`PrimalProof.verify` itself is allocation-free for all `n`).
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addBinary(-3);
    for (0..62) |_| _ = try m.addVar(0, 1, 0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2 },
        .{ .variable = 1, .coefficient = 2 },
        .{ .variable = 2, .coefficient = 1 },
    }, -ex.model.inf, 2.5);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    const inc = [_]f64{0.0} ** 65;
    var maybe_res = try ex.exact_lns.search(a, &m, &m, &lp, &inc, lp.x, .{
        .rins = false,
        .dins = false,
        .local_branching = false,
        .guided_diving = true,
        .max_dive_steps = 4,
    }, null);
    if (maybe_res) |*r| {
        defer r.deinit();
        try std.testing.expect(try r.verify(&m));
    }
}

test "exact_lns exhaustive OOM safety for sub-MIP neighborhoods and n=65 heap ownership" {
    try std.testing.checkAllAllocationFailures(g, oomExactLnsSubMip, .{});
    try std.testing.checkAllAllocationFailures(g, oomExactLns65, .{});
}

test "exact_lns validates finite LP incumbent root and options" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-1);
    _ = try m.addVar(0, 2, -1);
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const inc = [_]f64{ 0, 0 };
    for ([_]f64{ std.math.nan(f64), ex.model.inf, -ex.model.inf }) |bad| {
        const saved = lp.x[1];
        lp.x[1] = bad;
        try std.testing.expectError(error.InvalidSourceLp, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{}, null));
        lp.x[1] = saved;
        const bad_inc = [_]f64{ 0, bad };
        try std.testing.expectError(error.InvalidSourceLp, ex.exact_lns.searchModel(g, &m, &lp, &bad_inc, .{}, null));
        try std.testing.expectError(error.InvalidSourceLp, ex.exact_lns.search(g, &m, &m, &lp, &inc, &bad_inc, .{}, null));
    }
    try std.testing.expectError(error.InvalidOptions, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{ .lp_tolerance = 0 }, null));
    try std.testing.expectError(error.InvalidOptions, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{ .rins_agreement_tol = std.math.nan(f64) }, null));
}

test "exact_lns Clock.now last-observation mutation returns SourceMutated" {
    const Ctx = struct {
        target: *ex.Model,
        ticks: usize = 0,
        mutate_at: usize = std.math.maxInt(usize),
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (self.ticks == self.mutate_at) self.target.variables.items[0].cost -= 1;
            return @intCast(self.ticks);
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(-3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 1);
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const inc = [_]f64{ 0, 0 };
    var ctx = Ctx{ .target = &m };
    var stats = ex.exact_lns.Stats{};
    var result = (try ex.exact_lns.searchModel(g, &m, &lp, &inc, .{
        .clock = .{ .context = &ctx, .now = Ctx.now },
    }, &stats)).?;
    result.deinit();
    ctx.mutate_at = ctx.ticks;
    ctx.ticks = 0;
    try std.testing.expectError(error.SourceMutated, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{
        .clock = .{ .context = &ctx, .now = Ctx.now },
    }, &stats));
}

test "milp exact_rins_dins Clock.now rejects first and last source mutations" {
    const Ctx = struct {
        target: *ex.Model,
        ticks: usize = 0,
        mutate_at: usize = std.math.maxInt(usize),
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (self.ticks == self.mutate_at) self.target.variables.items[0].cost -= 1;
            return @intCast(self.ticks);
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(-3);
    _ = try m.addBinary(-4);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1 },
        .{ .variable = 1, .coefficient = 1 },
        .{ .variable = 2, .coefficient = 1 },
    }, -ex.model.inf, 1.5);
    var ctx = Ctx{ .target = &m };
    const options = ex.milp.Options{
        .cuts = false,
        .pump_iterations = 0,
        .exact_rins_dins = true,
        .exact_lns_options = .{
            .clock = .{ .context = &ctx, .now = Ctx.now },
            .max_time_ns = 1000000,
        },
    };
    var result = try m.solveMilp(options);
    try std.testing.expectEqual(ex.milp.Status.optimal, result.status);
    result.deinit();
    const last = ctx.ticks;
    try std.testing.expect(last > 1);
    for ([_]usize{ 1, last }) |mutate_at| {
        const saved_cost = m.variables.items[0].cost;
        ctx.mutate_at = mutate_at;
        ctx.ticks = 0;
        try std.testing.expectError(error.SourceMutated, m.solveMilp(options));
        m.variables.items[0].cost = saved_cost;
    }
}

fn oomMilpLnsClock65(allocator: std.mem.Allocator) !void {
    const Ctx = struct {
        ticks: i128 = 0,
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            return self.ticks;
        }
    };
    var m = ex.Model.init(allocator);
    defer m.deinit();
    for (0..65) |_| {
        const j = try m.addBinary(0);
        m.variables.items[j].upper = 0;
    }
    var ctx = Ctx{};
    var result = try m.solveMilp(.{
        .exact_rins_dins = true,
        .exact_lns_options = .{ .clock = .{ .context = &ctx, .now = Ctx.now } },
    });
    defer result.deinit();
    try std.testing.expectEqual(ex.milp.Status.optimal, result.status);
    try std.testing.expectEqual(@as(f64, 0), result.objective);
}

test "milp exact_rins_dins Clock.now n65 exhaustive OOM ownership" {
    try std.testing.checkAllAllocationFailures(g, oomMilpLnsClock65, .{});
}

test "exact_lns transient mutation and outer milp prevents post-latch restoration ticks" {
    const TransientClock = struct {
        original: *ex.Model,
        node: *ex.Model,
        lp: *ex.model.LpSolution,
        inc: *[3]f64,
        root: *[3]f64,
        kind: usize = 0,
        ticks: usize = 0,
        after_first: f64 = 0,
        after_second: f64 = 0,

        fn alter(c: *@This(), restore: bool) void {
            const delta: f64 = if (restore) -1.0 else 1.0;
            switch (c.kind) {
                0 => c.original.variables.items[0].cost -= delta,
                1 => c.node.variables.items[0].cost -= delta,
                2 => c.lp.source.variables.items[0].cost -= delta,
                3 => c.lp.x[0] += delta * 0.25,
                4 => c.lp.status = if (restore) .optimal else .iteration_limit,
                5 => c.inc[0] += delta,
                6 => c.root[0] += delta * 0.25,
                else => unreachable,
            }
        }

        fn now(ptr: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.ticks += 1;
            if (c.ticks == 1) {
                c.alter(false);
                c.after_first = c.original.variables.items[0].cost;
            }
            if (c.ticks == 2) {
                c.alter(true);
                c.after_second = c.original.variables.items[0].cost;
            }
            return @intCast(c.ticks);
        }
    };

    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(-3);
    _ = try m.addBinary(-4);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1 },
        .{ .variable = 1, .coefficient = 1 },
        .{ .variable = 2, .coefficient = 1 },
    }, -ex.model.inf, 1.5);

    var node = try m.clone(g);
    defer node.deinit();
    var lp = try node.solveLp(.{});
    defer lp.deinit();

    var inc = [_]f64{ 0, 0, 0 };
    var root: [3]f64 = undefined;
    @memcpy(&root, lp.x);

    // 1. Direct `exact_lns.search`: all 7 borrowed-input categories reject transient tick-1 mutate / tick-2 restore.
    for (0..7) |kind| {
        var clock = TransientClock{
            .original = &m,
            .node = &node,
            .lp = &lp,
            .inc = &inc,
            .root = &root,
            .kind = kind,
        };
        const opts = ex.exact_lns.Options{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_time_ns = 1000000,
            .rins_max_free_vars = 1,
            .dins_max_free_vars = 1,
            .rins_max_nodes = 4,
            .dins_max_nodes = 4,
            .local_branching_max_nodes = 4,
            .max_dive_steps = 4,
        };
        var stats = ex.exact_lns.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.exact_lns.search(g, &m, &node, &lp, &inc, &root, opts, &stats));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(usize, 0), stats.certified);
        try std.testing.expectEqual(@as(usize, 1), stats.rejected_source);
        if (kind == 0) {
            try std.testing.expectEqual(@as(f64, -3), clock.after_first);
            try std.testing.expectEqual(@as(f64, -2), clock.after_second);
            try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
        }
    }

    // 2. Direct `exact_lns.searchModel` with `max_time_ns == null` and `stats == null`.
    {
        var clock = TransientClock{
            .original = &m,
            .node = &m,
            .lp = &lp,
            .inc = &inc,
            .root = &root,
            .kind = 0,
        };
        try std.testing.expectError(error.SourceMutated, ex.exact_lns.searchModel(g, &m, &lp, &inc, .{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .rins_max_free_vars = 1,
            .dins_max_free_vars = 1,
            .rins_max_nodes = 4,
            .dins_max_nodes = 4,
            .local_branching_max_nodes = 4,
            .max_dive_steps = 4,
        }, null));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -3), clock.after_first);
        try std.testing.expectEqual(@as(f64, -2), clock.after_second);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
    }

    // 3. Direct `exact_lns.search` when incumbent is already optimal (null-return path) still rejects transient mutation.
    {
        var opt_inc = [_]f64{ 0, 0, 1 };
        var clock = TransientClock{
            .original = &m,
            .node = &node,
            .lp = &lp,
            .inc = &opt_inc,
            .root = &root,
            .kind = 0,
        };
        var stats = ex.exact_lns.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.exact_lns.search(g, &m, &node, &lp, &opt_inc, &root, .{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_time_ns = 1000000,
        }, &stats));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
    }

    // 4. Outer `Model.solveMilp` with `exact_rins_dins = true` rejects identical transient mutation.
    {
        var clock = TransientClock{
            .original = &m,
            .node = &node,
            .lp = &lp,
            .inc = &inc,
            .root = &root,
            .kind = 0,
        };
        const opts = ex.exact_lns.Options{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_time_ns = 1000000,
            .rins_max_free_vars = 1,
            .dins_max_free_vars = 1,
            .rins_max_nodes = 4,
            .dins_max_nodes = 4,
            .local_branching_max_nodes = 4,
            .max_dive_steps = 4,
        };
        try std.testing.expectError(error.SourceMutated, m.solveMilp(.{
            .cuts = false,
            .pump_iterations = 0,
            .max_nodes = 32,
            .exact_rins_dins = true,
            .exact_lns_options = opts,
        }));
        // The outer solve now suppresses all callbacks after the mutation latch;
        // tick 2 must NOT run just to restore the borrowed source during cleanup.
        try std.testing.expectEqual(@as(usize, 1), clock.ticks);
        try std.testing.expectEqual(@as(f64, -3), clock.after_first);
        try std.testing.expectEqual(@as(f64, 0), clock.after_second);
        clock.alter(true); // Restore explicitly in the caller, not in a forbidden tick.
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
    }
}
