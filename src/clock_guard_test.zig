const std = @import("std");
const ex = @import("root.zig");
const zh = ex.exact_zero_half;
const ds = ex.dual_simplex;
const milp = ex.milp;

fn cycle5(a: std.mem.Allocator) !ex.Model {
    var m = ex.Model.init(a);
    errdefer m.deinit();
    for (0..5) |_| _ = try m.addBinary(-1.0);
    for (0..5) |i| {
        _ = try m.addConstraint(&.{
            .{ .variable = i, .coefficient = 1.0 },
            .{ .variable = (i + 1) % 5, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
    }
    return m;
}

test "ClockGuard v2 blocker 1: nested monotonic deadline rolls back expired Zero-Half batch" {
    const a = std.testing.allocator;
    var c5 = try cycle5(a);
    defer c5.deinit();
    const MonoClk = struct {
        ticks: usize = 0,
        seq: [5]i128 = .{ 0, 30, 60, 110, 150 },
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const v = self.seq[@min(self.ticks, self.seq.len - 1)];
            self.ticks += 1;
            return v;
        }
    };
    var clk = MonoClk{};
    var sol = try milp.solve(&c5, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_max_rounds = 2,
        .exact_zero_half_cuts_options = .{
            .clock = .{ .context = &clk, .now = MonoClk.now },
            .max_time_ns = 100,
        },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 4), clk.ticks);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_zero_half_cuts_stats.admitted);
    try std.testing.expect(sol.exact_zero_half_cuts_stats.stopped_budget >= 1);
}

test "ClockGuard v2 blocker 2: positive i128 elapsed overflow stops the MILP cut stage" {
    const a = std.testing.allocator;
    var c5 = try cycle5(a);
    defer c5.deinit();
    const OverflowClk = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return if (self.ticks == 1) std.math.minInt(i128) else std.math.maxInt(i128);
        }
    };
    var clk = OverflowClk{};
    var sol = try milp.solve(&c5, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_max_rounds = 2,
        .exact_zero_half_cuts_options = .{
            .clock = .{ .context = &clk, .now = OverflowClk.now },
            .max_time_ns = 100,
        },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 2), clk.ticks);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_zero_half_cuts_stats.admitted);
    try std.testing.expect(sol.exact_zero_half_cuts_stats.stopped_budget >= 1);
}

test "ClockGuard v2 blocker 3: exact presolve deadline prevents nested solves and cold fallback" {
    const a = std.testing.allocator;
    var m = ex.Model.init(a);
    defer m.deinit();
    const tiny = std.math.ldexp(@as(f64, 1.0), -35);
    _ = try m.addVar(1.0, 1.0, 0.0);
    _ = try m.addVar(0.0, ex.model.inf, -1.0);
    _ = try m.addVar(0.0, ex.model.inf, 1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = tiny },
        .{ .variable = 2, .coefficient = -tiny },
    }, 2.0, ex.model.inf);

    const ExpClk = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return if (self.ticks == 1) 0 else 500;
        }
    };
    var clk = ExpClk{};
    var st = ds.Stats{};
    try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(a, &m, .{
        .tolerance = 1e-12,
        .exact_presolve = true,
        .exact_presolve_options = .{
            .enable_singleton_rows = false,
            .enable_dual_column_fixing = false,
            .enable_implied_free = false,
            .enable_forcing_and_redundant_rows = false,
            .enable_dominated_columns = false,
        },
        .clock = .{ .context = &clk, .now = ExpClk.now },
        .max_time_ns = 100,
    }, &st));
    try std.testing.expectEqual(@as(usize, 2), clk.ticks);
    try std.testing.expect(!st.used_cold_fallback);
}

test "ClockGuard v2 blocker 4: shared sibling clocks freeze on deadline and source mutation" {
    const a = std.testing.allocator;
    var c5 = try cycle5(a);
    defer c5.deinit();
    const SharedDeadlineClk = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };
    var dclk = SharedDeadlineClk{};
    var sol = try milp.solve(&c5, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_options = .{
            .clock = .{ .context = &dclk, .now = SharedDeadlineClk.now },
            .max_time_ns = 0,
        },
        .exact_rins_dins = true,
        .exact_lns_options = .{
            .clock = .{ .context = &dclk, .now = SharedDeadlineClk.now },
            .max_time_ns = 0,
        },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 1), dclk.ticks);

    const SharedMutClk = struct {
        ticks: usize = 0,
        mp: *ex.Model,
        saved: f64 = 0.0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == 1) {
                self.saved = self.mp.variables.items[0].cost;
                self.mp.variables.items[0].cost = -9.0;
            } else if (self.ticks == 2) {
                self.mp.variables.items[0].cost = self.saved;
            }
            return @as(i128, @intCast(self.ticks)) * 10;
        }
    };
    var mclk = SharedMutClk{ .mp = &c5 };
    try std.testing.expectError(error.SourceMutated, milp.solve(&c5, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_options = .{
            .clock = .{ .context = &mclk, .now = SharedMutClk.now },
        },
        .exact_rc_fix = true,
        .exact_rc_fix_options = .{
            .clock = .{ .context = &mclk, .now = SharedMutClk.now },
        },
    }));
    try std.testing.expectEqual(@as(usize, 1), mclk.ticks);
    c5.variables.items[0].cost = mclk.saved;
}

const cg = @import("clock_guard.zig");

const SequenceClock = struct {
    ticks: usize = 0,
    fn now(ctx: *anyopaque) i128 {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const seq = [_]i128{ 0, 60, 110, 150 };
        const tick = seq[@min(self.ticks, seq.len - 1)];
        self.ticks += 1;
        return tick;
    }
    fn valid(_: *anyopaque) bool {
        return true;
    }
};

test "ClockGuard v2 nested derive inherits remaining deadline and preexisting stop/source latches" {
    const a = std.testing.allocator;
    var m = try cycle5(a);
    defer m.deinit();
    const refs = [_]zh.RowRef{
        .{ .row = 0, .sign = .upper }, .{ .row = 1, .sign = .upper },
        .{ .row = 2, .sign = .upper }, .{ .row = 3, .sign = .upper },
        .{ .row = 4, .sign = .upper },
    };
    const x = [_]f64{0.5} ** 5;
    var raw = SequenceClock{};
    var parent = cg.ObserverLatch{ .budget_ns = 100 };
    var wrapped = cg.GuardedClock{
        .inner = .{ .context = &raw, .now = SequenceClock.now },
        .observer = &parent,
        .validation_context = &raw,
        .validate = SequenceClock.valid,
    };
    _ = cg.GuardedClock.now(&wrapped); // Outer start = 0; inner start = 60.
    var stats = zh.Stats{};
    try std.testing.expectError(error.TimeLimit, zh.deriveSubset(a, &m, &refs, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
        .max_time_ns = 100,
    }, &stats));
    try std.testing.expectEqual(@as(usize, 3), raw.ticks);
    try std.testing.expect(parent.expired);
    try std.testing.expectEqual(@as(usize, 0), stats.compiled);
    // Constructing a brand-new child cannot restart a frozen upstream window.
    try std.testing.expectError(error.TimeLimit, zh.deriveSubset(a, &m, &refs, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
        .max_time_ns = 100,
    }, null));
    try std.testing.expectEqual(@as(usize, 3), raw.ticks);
    parent = .{};
    parent.stop();
    try std.testing.expectError(error.TimeLimit, zh.deriveSubset(a, &m, &refs, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
    }, null));
    try std.testing.expectEqual(@as(usize, 3), raw.ticks);
    parent = .{};
    parent.rejectSource();
    try std.testing.expectError(error.SourceMutated, zh.deriveSubset(a, &m, &refs, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
    }, null));
    try std.testing.expectEqual(@as(usize, 3), raw.ticks);
}

test "ClockGuard v2 separator to derive nested expiry rolls back every appended row" {
    var m = try cycle5(std.testing.allocator);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var raw = SequenceClock{};
    var stats = zh.Stats{};
    const before = m.constraints.items.len;
    const count = try zh.separate(&m, &lp, 8, .{
        .clock = .{ .context = &raw, .now = SequenceClock.now },
        .max_time_ns = 100,
    }, &stats);
    try std.testing.expectEqual(@as(usize, 0), count);
    try std.testing.expectEqual(before, m.constraints.items.len);
    try std.testing.expectEqual(@as(usize, 0), stats.admitted);
    try std.testing.expect(stats.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 3), raw.ticks);
}

const stage_fields = .{
    .{ "exact_zero_half_cuts_options", "exact_zero_half_cuts" },
    .{ "exact_lns_options", "exact_rins_dins" },
    .{ "exact_rc_fix_options", "exact_rc_fix" },
    .{ "exact_heuristic_options", "exact_primal_heuristic" },
    .{ "exact_aggr_cuts_options", "exact_aggr_cuts" },
    .{ "exact_mir_options", "exact_mir" },
    .{ "exact_gmi_options", "exact_gmi" },
    .{ "exact_cover_options", "exact_cover" },
    .{ "exact_presolve_options", "exact_presolve" },
    .{ "exact_coeff_tighten_options", "exact_coeff_tighten" },
    .{ "exact_conflict_options", "exact_conflict_clique" },
    .{ "exact_implied_bounds_options", "exact_implied_bounds" },
    .{ "exact_dual_options", "exact_dual_bound" },
    .{ "exact_structural_presolve_options", "exact_structural_presolve" },
};

const StageClock = struct {
    ticks: usize = 0,
    mutate: ?*ex.Model = null,
    fn now(ctx: *anyopaque) i128 {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        c.ticks += 1;
        if (c.mutate) |m| m.variables.items[0].cost -= 1;
        return @intCast(c.ticks);
    }
};

test "ClockGuard v2 all fourteen option clocks authenticate original once and freeze source mutation" {
    inline for (stage_fields) |fields| {
        var m = try cycle5(std.testing.allocator);
        defer m.deinit();
        var clock = StageClock{ .mutate = &m };
        var opts = milp.Options{ .cuts = false, .max_nodes = 32 };
        @field(opts, fields[1]) = true;
        @field(opts, fields[0]).clock = .{ .context = &clock, .now = StageClock.now };
        try std.testing.expectError(error.SourceMutated, milp.solve(&m, opts));
        try std.testing.expectEqual(@as(usize, 1), clock.ticks);
    }
}

test "ClockGuard v2 all fourteen sibling clocks deduplicate by caller identity on zero deadline" {
    inline for (stage_fields) |fields| {
        var m = try cycle5(std.testing.allocator);
        defer m.deinit();
        var clock = StageClock{};
        var opts = milp.Options{
            .cuts = false,
            .max_nodes = 32,
            .exact_zero_half_cuts = true,
            .exact_zero_half_cuts_options = .{ .clock = .{ .context = &clock, .now = StageClock.now }, .max_time_ns = 0 },
        };
        @field(opts, fields[1]) = true;
        @field(opts, fields[0]).clock = .{ .context = &clock, .now = StageClock.now };
        var result = try milp.solve(&m, opts);
        defer result.deinit();
        try std.testing.expectEqual(@as(usize, 1), clock.ticks);
        try std.testing.expectEqual(@as(usize, 0), result.exact_zero_half_cuts_stats.admitted);
    }
}

test "ClockGuard v2 distinct caller clocks share source rejection without further sibling callbacks" {
    inline for (stage_fields) |fields| {
        var m = try cycle5(std.testing.allocator);
        defer m.deinit();
        var first = StageClock{ .mutate = &m };
        var second = StageClock{ .mutate = &m };
        var opts = milp.Options{
            .cuts = false,
            .max_nodes = 32,
            .exact_zero_half_cuts = true,
            .exact_zero_half_cuts_options = .{ .clock = .{ .context = &first, .now = StageClock.now } },
        };
        @field(opts, fields[1]) = true;
        @field(opts, fields[0]).clock = .{ .context = &second, .now = StageClock.now };
        try std.testing.expectError(error.SourceMutated, milp.solve(&m, opts));
        try std.testing.expectEqual(@as(usize, 1), first.ticks + second.ticks);
    }
}

test "ClockGuard v2 exact presolve option clock alone authenticates mutations and deadline" {
    const C = struct {
        ticks: usize = 0,
        mutate: ?*ex.Model = null,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            if (c.mutate) |m| m.variables.items[0].cost -= 1;
            return @intCast(c.ticks);
        }
    };
    var m = try cycle5(std.testing.allocator);
    defer m.deinit();
    var c = C{ .mutate = &m };
    try std.testing.expectError(error.SourceMutated, ds.solveLp(std.testing.allocator, &m, .{
        .exact_presolve = true,
        .exact_presolve_options = .{ .clock = .{ .context = &c, .now = C.now } },
    }, null));
    try std.testing.expectEqual(@as(usize, 1), c.ticks);
    m.variables.items[0].cost += 1;
    c = .{};
    var stats = ds.Stats{};
    try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(std.testing.allocator, &m, .{
        .exact_presolve = true,
        .exact_presolve_options = .{ .clock = .{ .context = &c, .now = C.now }, .max_time_ns = 0 },
    }, &stats));
    try std.testing.expectEqual(@as(usize, 1), c.ticks);
    try std.testing.expect(!stats.used_cold_fallback);
}

test "ClockGuard v3 ignorable inner skips keep parent live while explicit parent stop freezes cleanup" {
    var m = try cycle5(std.testing.allocator);
    defer m.deinit();
    var raw = SequenceClock{};
    var parent = cg.ObserverLatch{};
    var wrapped = cg.GuardedClock{
        .inner = .{ .context = &raw, .now = SequenceClock.now },
        .observer = &parent,
        .validation_context = &raw,
        .validate = SequenceClock.valid,
    };
    const x = [_]f64{0.5} ** 5;
    // Local stop() on an ignorable candidate skip MUST NOT poison the parent latch.
    try std.testing.expectError(error.ZeroCut, zh.deriveSubset(std.testing.allocator, &m, &.{.{ .row = 0, .sign = .upper }}, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
    }, null));
    try std.testing.expect(!parent.stopped and !parent.expired and !parent.mutated);
    const refs = [_]zh.RowRef{
        .{ .row = 0, .sign = .upper }, .{ .row = 1, .sign = .upper },
        .{ .row = 2, .sign = .upper }, .{ .row = 3, .sign = .upper },
        .{ .row = 4, .sign = .upper },
    };
    var proof = try zh.deriveSubset(std.testing.allocator, &m, &refs, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
    }, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // Once the parent itself stops, subsequent defer/errdefer cleanup and children perform zero callbacks.
    parent.stop();
    const ticks = raw.ticks;
    const Cleanup = struct {
        fn run(clock: *cg.GuardedClock) !void {
            defer _ = cg.GuardedClock.now(clock);
            errdefer _ = cg.GuardedClock.now(clock);
            return error.CleanupError;
        }
    };
    try std.testing.expectError(error.CleanupError, Cleanup.run(&wrapped));
    try std.testing.expectEqual(ticks, raw.ticks);
    try std.testing.expectError(error.TimeLimit, zh.deriveSubset(std.testing.allocator, &m, &.{.{ .row = 0, .sign = .upper }}, &x, .{
        .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
    }, null));
    try std.testing.expectEqual(ticks, raw.ticks);
}

test "ClockGuard v2 distinct presolve clock cannot bypass the outer solver deadline" {
    var m = try cycle5(std.testing.allocator);
    defer m.deinit();
    const Outer = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            return if (c.ticks == 1) 0 else 110;
        }
    };
    var outer = Outer{};
    var presolve = StageClock{};
    var stats = ds.Stats{};
    try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(std.testing.allocator, &m, .{
        .exact_presolve = true,
        .clock = .{ .context = &outer, .now = Outer.now },
        .max_time_ns = 100,
        .exact_presolve_options = .{ .clock = .{ .context = &presolve, .now = StageClock.now } },
    }, &stats));
    try std.testing.expectEqual(@as(usize, 2), outer.ticks);
    try std.testing.expectEqual(@as(usize, 0), presolve.ticks);
    try std.testing.expect(!stats.used_cold_fallback);
}

test "ClockGuard v2 deduplication requires BOTH caller context and function identity" {
    const C = struct {
        a: usize = 0,
        b: usize = 0,
        fn aNow(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.a += 1;
            return @intCast(c.a);
        }
        fn bNow(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.b += 1;
            return @intCast(c.b);
        }
    };
    inline for (.{ false, true }) |same_context| {
        var m = try cycle5(std.testing.allocator);
        defer m.deinit();
        var first = C{};
        var second = C{};
        const b_context = if (same_context) &first else &second;
        var result = try milp.solve(&m, .{
            .cuts = false,
            .exact_zero_half_cuts = true,
            .exact_zero_half_cuts_options = .{ .clock = .{ .context = &first, .now = C.aNow }, .max_time_ns = 0 },
            .exact_rins_dins = true,
            .exact_lns_options = .{ .clock = .{ .context = b_context, .now = if (same_context) C.bNow else C.aNow } },
        });
        defer result.deinit();
        try std.testing.expectEqual(@as(usize, 1), first.a);
        if (same_context) {
            try std.testing.expect(first.b > 1);
        } else {
            try std.testing.expect(second.a > 1);
        }
    }
}

test "ClockGuard v3 Contract 1: passive and large-budget clocks preserve Zero-Half cuts across ignorable skips" {
    const a = std.testing.allocator;
    const StepClock = struct {
        ticks: usize = 0,
        step_ns: i128 = 10,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * self.step_ns;
        }
    };
    var m = ex.Model.init(a);
    defer m.deinit();
    for (0..5) |_| _ = try m.addBinary(-1.0);
    for (0..3) |_| _ = try m.addBinary(-1.0);
    _ = try m.addBinary(100.0);
    for (0..5) |i| {
        _ = try m.addConstraint(&.{
            .{ .variable = i, .coefficient = 1.0 },
            .{ .variable = (i + 1) % 5, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
    }
    _ = try m.addConstraint(&.{ .{ .variable = 5, .coefficient = 1.0 }, .{ .variable = 6, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    _ = try m.addConstraint(&.{ .{ .variable = 6, .coefficient = 1.0 }, .{ .variable = 7, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    _ = try m.addConstraint(&.{ .{ .variable = 7, .coefficient = 1.0 }, .{ .variable = 5, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 5, .coefficient = 100000.0 },
        .{ .variable = 6, .coefficient = 100000.0 },
        .{ .variable = 7, .coefficient = 100000.0 },
        .{ .variable = 8, .coefficient = 3.0 },
    }, -ex.model.inf, 100002.0);

    var m_clk = try m.clone(a);
    defer m_clk.deinit();
    var lp_clk = try m_clk.solveLp(.{});
    defer lp_clk.deinit();
    var pclk = StepClock{ .step_ns = 10 };
    var st_clk = zh.Stats{};
    const cuts_clk = try zh.separate(&m_clk, &lp_clk, 8, .{
        .clock = .{ .context = &pclk, .now = StepClock.now },
        .max_time_ns = null,
    }, &st_clk);
    try std.testing.expectEqual(@as(usize, 4), cuts_clk);
    try std.testing.expectEqual(@as(usize, 0), st_clk.stopped_budget);

    var mclk = StepClock{ .step_ns = 10 };
    var sol_clk = try milp.solve(&m, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_options = .{
            .clock = .{ .context = &mclk, .now = StepClock.now },
            .max_time_ns = 10_000_000_000,
        },
    });
    defer sol_clk.deinit();
    try std.testing.expectEqual(@as(usize, 4), sol_clk.exact_zero_half_cuts_stats.admitted);
    try std.testing.expectEqual(@as(usize, 0), sol_clk.exact_zero_half_cuts_stats.stopped_budget);
    try std.testing.expectEqual(@as(usize, 1), sol_clk.nodes);
}

test "ClockGuard v3 Contract 2: expired positive-budget shared MILP clock and i128 overflow stop all sibling/internal stages" {
    const a = std.testing.allocator;
    const StepClock = struct {
        ticks: usize = 0,
        step_ns: i128 = 100,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * self.step_ns;
        }
    };
    var m = ex.Model.init(a);
    defer m.deinit();
    for (0..12) |j| _ = try m.addBinary(-@as(f64, @floatFromInt((j % 5) + 2)));
    for (0..5) |i| {
        _ = try m.addConstraint(&.{
            .{ .variable = i, .coefficient = 1.0 },
            .{ .variable = (i + 1) % 5, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
    }
    _ = try m.addConstraint(&.{
        .{ .variable = 5, .coefficient = 3.0 }, .{ .variable = 6, .coefficient = 4.0 },
        .{ .variable = 7, .coefficient = 5.0 }, .{ .variable = 8, .coefficient = 6.0 },
        .{ .variable = 9, .coefficient = 7.0 },
    }, -ex.model.inf, 10.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 7, .coefficient = 2.0 },  .{ .variable = 8, .coefficient = 3.0 },
        .{ .variable = 9, .coefficient = 4.0 },  .{ .variable = 10, .coefficient = 5.0 },
        .{ .variable = 11, .coefficient = 6.0 },
    }, -ex.model.inf, 9.0);

    var shared_clk = StepClock{ .step_ns = 100 };
    var sol = try milp.solve(&m, .{
        .cuts = false,
        .max_nodes = 16,
        .exact_gmi = true,
        .exact_gmi_options = .{ .clock = .{ .context = &shared_clk, .now = StepClock.now }, .max_time_ns = 50 },
        .exact_mir = true,
        .exact_mir_options = .{ .clock = .{ .context = &shared_clk, .now = StepClock.now }, .max_time_ns = 50 },
        .exact_cover = true,
        .exact_cover_options = .{ .clock = .{ .context = &shared_clk, .now = StepClock.now }, .max_time_ns = 50 },
        .exact_aggr_cuts = true,
        .exact_aggr_cuts_options = .{ .clock = .{ .context = &shared_clk, .now = StepClock.now }, .max_time_ns = 50 },
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_options = .{ .clock = .{ .context = &shared_clk, .now = StepClock.now }, .max_time_ns = 50 },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 2), shared_clk.ticks);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_cover_stats.admitted);
    try std.testing.expect(sol.exact_cover_stats.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_mir_stats.admitted);
    try std.testing.expect(sol.exact_mir_stats.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_aggr_cuts_stats.admitted);
    try std.testing.expect(sol.exact_aggr_cuts_stats.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_zero_half_cuts_stats.admitted);
    try std.testing.expect(sol.exact_zero_half_cuts_stats.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_gmi_stats.admitted);
    try std.testing.expect(sol.exact_gmi_stats.stopped_budget >= 1);

    // Positive signed i128 overflow (`minInt -> maxInt`) inside exact_presolve saturates to maxInt(u64) and stops cleanly.
    const OvClk = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return if (self.ticks == 1) std.math.minInt(i128) else std.math.maxInt(i128);
        }
    };
    var oclk = OvClk{};
    var pre_st = ex.exact_presolve.Stats{};
    var pre_res = try ex.exact_presolve.presolve(a, &m, .{
        .relax_integrality = true,
        .clock = .{ .context = &oclk, .now = OvClk.now },
        .max_time_ns = 100,
    }, &pre_st);
    defer pre_res.deinit();
    try std.testing.expect(pre_st.stopped_budget >= 1);
    try std.testing.expectEqual(@as(usize, 0), pre_st.rounds);

    // Direct call to exact_cover.separate with an already-expired GuardedClock admits 0 cuts and increments stopped_budget.
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var m_cov = try m.clone(a);
    defer m_cov.deinit();
    var raw = SequenceClock{};
    var expired_parent = cg.ObserverLatch{ .budget_ns = 50 };
    expired_parent.observe(100);
    expired_parent.observe(200);
    try std.testing.expect(expired_parent.expired);
    var expired_wrapped = cg.GuardedClock{
        .inner = .{ .context = &raw, .now = SequenceClock.now },
        .observer = &expired_parent,
        .validation_context = &raw,
        .validate = SequenceClock.valid,
    };
    var cov_st = ex.exact_cover.Stats{};
    const cov_added = try ex.exact_cover.separate(&m_cov, &lp, 8, .{
        .clock = .{ .context = &expired_wrapped, .now = cg.GuardedClock.now },
        .max_time_ns = 50,
    }, &cov_st);
    try std.testing.expectEqual(@as(usize, 0), cov_added);
    try std.testing.expectEqual(@as(usize, 1), cov_st.stopped_budget);
    try std.testing.expectEqual(@as(usize, 0), raw.ticks);
}

test "ClockGuard v3 Contract 3 & 4: presolve fallback preserves outer deadline and distinct presolve clock does not expire outer clock" {
    const a = std.testing.allocator;
    // Contract 3: non-deadline reduced solve failure must keep outer guard live for fallback solve.
    {
        var prng = std.Random.DefaultPrng.init(22);
        const rnd = prng.random();
        var m = ex.Model.init(a);
        defer m.deinit();
        for (0..5) |_| {
            const lo: f64 = 0.0;
            const hi: f64 = if (rnd.boolean()) 1.0 else ex.model.inf;
            const c: f64 = @as(f64, @floatFromInt(rnd.intRangeAtMost(i32, -4, 4)));
            _ = try m.addVar(lo, hi, c);
        }
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 1.0, 1.0);
        for (0..4) |_| {
            const v1 = rnd.uintLessThan(usize, 5);
            const v2 = (v1 + 1 + rnd.uintLessThan(usize, 4)) % 5;
            const c1: f64 = @as(f64, @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)));
            const c2: f64 = @as(f64, @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)));
            if (c1 == 0 and c2 == 0) continue;
            const rhs: f64 = @as(f64, @floatFromInt(rnd.intRangeAtMost(i32, 0, 5)));
            _ = try m.addConstraint(&.{ .{ .variable = v1, .coefficient = c1 }, .{ .variable = v2, .coefficient = c2 } }, -ex.model.inf, rhs);
        }
        const FallbackExpireClk = struct {
            ticks: usize = 0,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.ticks += 1;
                if (self.ticks >= 6) return 1_000_000;
                return @as(i128, @intCast(self.ticks)) * 10;
            }
        };
        var fclk = FallbackExpireClk{};
        var st = ds.Stats{};
        try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(a, &m, .{
            .exact_presolve = true,
            .max_iterations = 2,
            .clock = .{ .context = &fclk, .now = FallbackExpireClk.now },
            .max_time_ns = 100,
        }, &st));
        try std.testing.expect(fclk.ticks >= 6);

        // Live mutation during fallback solve MUST also be caught!
        const FallbackMutClk = struct {
            ticks: usize = 0,
            mp: *ex.Model,
            saved: f64 = 0.0,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.ticks += 1;
                if (self.ticks == 6) {
                    self.saved = self.mp.variables.items[0].cost;
                    self.mp.variables.items[0].cost = self.saved - 1.0;
                }
                return @as(i128, @intCast(self.ticks)) * 10;
            }
        };
        var fmclk = FallbackMutClk{ .mp = &m };
        var st_mut = ds.Stats{};
        try std.testing.expectError(error.SourceMutated, ds.solveLp(a, &m, .{
            .exact_presolve = true,
            .max_iterations = 2,
            .clock = .{ .context = &fmclk, .now = FallbackMutClk.now },
            .max_time_ns = 10_000_000_000,
        }, &st_mut));
        try std.testing.expectEqual(@as(usize, 6), fmclk.ticks);
        m.variables.items[0].cost = fmclk.saved;
    }

    // Contract 4: distinct exact_presolve_options.clock budget expiry must NOT expire outer distinct options.clock.
    {
        const StepClock = struct {
            ticks: usize = 0,
            step_ns: i128 = 10,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.ticks += 1;
                return @as(i128, @intCast(self.ticks)) * self.step_ns;
            }
        };
        var c5 = try cycle5(a);
        defer c5.deinit();
        var outer_clk = StepClock{ .step_ns = 10 };
        var pre_clk = StepClock{ .step_ns = 10 };
        var st = ds.Stats{};
        var sol = try ds.solveLp(a, &c5, .{
            .exact_presolve = true,
            .clock = .{ .context = &outer_clk, .now = StepClock.now },
            .max_time_ns = 10_000_000_000,
            .exact_presolve_options = .{
                .clock = .{ .context = &pre_clk, .now = StepClock.now },
                .max_time_ns = 0,
            },
        }, &st);
        defer sol.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, sol.status);
        try std.testing.expectEqual(@as(usize, 1), pre_clk.ticks);
        try std.testing.expect(outer_clk.ticks >= 2);
    }
}

test "ClockGuard v3 all fourteen exact stages stop on expired or rejected upstream state without callbacks" {
    const a = std.testing.allocator;
    var m = try cycle5(a);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const incumbent = [_]f64{0} ** 5;
    inline for (.{ false, true }) |rejected| {
        var raw = StageClock{};
        var parent = cg.ObserverLatch{ .budget_ns = 50, .last = 200, .stopped = true, .expired = !rejected, .mutated = rejected };
        var wrapped = cg.GuardedClock{
            .inner = .{ .context = &raw, .now = StageClock.now },
            .observer = &parent,
            .validation_context = &raw,
            .validate = SequenceClock.valid,
        };
        inline for (.{ ex.exact_cover, ex.exact_mir, ex.exact_gmi, ex.exact_aggr_cuts, ex.exact_zero_half }) |stage| {
            var st = stage.Stats{};
            const before = m.constraints.items.len;
            try std.testing.expectEqual(@as(usize, 0), try stage.separate(&m, &lp, 8, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st));
            try std.testing.expectEqual(before, m.constraints.items.len);
            try std.testing.expectEqual(@as(usize, 0), st.admitted);
            if (rejected) {
                try std.testing.expect(st.rejected_source >= 1);
            } else {
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_rc_fix.Stats{};
            try std.testing.expectError(if (rejected) error.SourceMutated else error.TimeLimit, ex.exact_rc_fix.deriveFromLp(a, &m, &lp, &incumbent, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st, null));
            if (!rejected) try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
        }
        {
            var st = ex.exact_heuristic.Stats{};
            const res = ex.exact_heuristic.search(a, &m, &m, &lp, &incumbent, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                try std.testing.expectEqual(null, try res);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_lns.Stats{};
            const res = ex.exact_lns.search(a, &m, &m, &lp, &incumbent, null, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                try std.testing.expectEqual(null, try res);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_presolve.Stats{};
            const res = ex.exact_presolve.presolve(a, &m, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                var pre = try res;
                defer pre.deinit();
                try std.testing.expectEqual(ex.exact_presolve.Status.unchanged, pre.status);
                try std.testing.expectEqual(@as(usize, 0), st.rounds);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.rational_presolve.Stats{};
            const res = ex.rational_presolve.presolve(a, &m, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                var pre = try res;
                defer pre.deinit();
                try std.testing.expectEqual(ex.rational_presolve.Status.unchanged, pre.status);
                try std.testing.expectEqual(@as(usize, 0), st.rounds);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_coeff_tighten.Stats{};
            const res = ex.exact_coeff_tighten.tighten(a, &m, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                var pre = try res;
                defer pre.deinit();
                try std.testing.expectEqual(ex.exact_coeff_tighten.Status.unchanged, pre.status);
                try std.testing.expectEqual(@as(usize, 0), pre.proofs.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_conflict.Stats{};
            const res = ex.exact_conflict.buildGraph(a, &m, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                var graph = try res;
                defer graph.deinit();
                try std.testing.expectEqual(@as(usize, 0), graph.edges.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
            }
        }
        {
            var st = ex.exact_implied_bounds.Stats{};
            const res = ex.exact_implied_bounds.buildTable(a, &m, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                .max_time_ns = 50,
            }, &st);
            if (rejected) {
                try std.testing.expectError(error.SourceMutated, res);
            } else {
                var table = try res;
                defer table.deinit();
                try std.testing.expectEqual(@as(usize, 0), table.proofs.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expectEqual(@as(usize, 0), try ex.exact_implied_bounds.separateWithTable(&m, &table, &lp, 8, .{
                    .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st));
                try std.testing.expectEqual(@as(usize, 2), st.stopped_budget);
            }
        }
        {
            var st = ex.rational_dual.Stats{};
            try std.testing.expectError(if (rejected) error.SourceMutated else error.TimeLimit, ex.rational_dual.certifyLp(a, &m, &lp, .{
                .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
            }, &st));
            if (!rejected) try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
        }
        try std.testing.expectEqual(@as(usize, 0), raw.ticks);
    }
}

test "ClockGuard v3 wrapping the caller clock preserves deadline identity without linking distinct domains" {
    var m = try cycle5(std.testing.allocator);
    defer m.deinit();
    var raw = StageClock{};
    var other = StageClock{};
    var parent = cg.ObserverLatch{};
    var wrapped = cg.GuardedClock{
        .inner = .{ .context = &raw, .now = StageClock.now },
        .observer = &parent,
        .validation_context = &raw,
        .validate = SequenceClock.valid,
    };
    const raw_clock = cg.Clock{ .context = &raw, .now = StageClock.now };
    const wrapped_clock = cg.Clock{ .context = &wrapped, .now = cg.GuardedClock.now };
    try std.testing.expect(cg.GuardedClock.sameDeadline(raw_clock, wrapped_clock));
    try std.testing.expect(!cg.GuardedClock.sameDeadline(raw_clock, cg.Clock{ .context = &other, .now = StageClock.now }));
    try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(std.testing.allocator, &m, .{
        .exact_presolve = true,
        .clock = .{ .context = &raw, .now = StageClock.now },
        .max_time_ns = 10_000_000_000,
        .exact_presolve_options = .{
            .clock = .{ .context = &wrapped, .now = cg.GuardedClock.now },
            .max_time_ns = 0,
        },
    }, null));
    try std.testing.expectEqual(@as(usize, 1), raw.ticks);
}

test "ClockGuard v3 expired constructors skip unsupported dyadics and retain OOM-atomic empty results" {
    const a = std.testing.allocator;
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-1.0);
    _ = try m.addVar(0x1p-127, 1.0, 0.0);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 0x1p-127 }}, -ex.model.inf, 1.0);
    var raw = StageClock{};
    var parent = cg.ObserverLatch{ .budget_ns = 50, .last = 200, .stopped = true, .expired = true };
    var wrapped = cg.GuardedClock{
        .inner = .{ .context = &raw, .now = StageClock.now },
        .observer = &parent,
        .validation_context = &raw,
        .validate = SequenceClock.valid,
    };
    const Runner = struct {
        fn run(alloc: std.mem.Allocator, source: *const ex.Model, clock: *cg.GuardedClock) !void {
            {
                var st = ex.exact_presolve.Stats{};
                var result = try ex.exact_presolve.presolve(alloc, source, .{
                    .clock = .{ .context = clock, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st);
                defer result.deinit();
                try std.testing.expectEqual(ex.exact_presolve.Status.unchanged, result.status);
                try std.testing.expectEqual(@as(usize, 0), st.rounds);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expectEqual(@as(usize, 0), result.steps.len);
            }
            {
                var st = ex.exact_conflict.Stats{};
                var result = try ex.exact_conflict.buildGraph(alloc, source, .{
                    .clock = .{ .context = clock, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st);
                defer result.deinit();
                try std.testing.expectEqual(@as(usize, 0), result.edges.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expect(try result.verify(source));
            }
            {
                var st = ex.exact_implied_bounds.Stats{};
                var result = try ex.exact_implied_bounds.buildTable(alloc, source, .{
                    .clock = .{ .context = clock, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st);
                defer result.deinit();
                try std.testing.expectEqual(@as(usize, 0), result.proofs.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expect(try result.verify(source));
            }
            {
                var st = ex.exact_coeff_tighten.Stats{};
                var result = try ex.exact_coeff_tighten.tighten(alloc, source, .{
                    .clock = .{ .context = clock, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st);
                defer result.deinit();
                try std.testing.expectEqual(ex.exact_coeff_tighten.Status.unchanged, result.status);
                try std.testing.expectEqual(@as(usize, 0), result.proofs.len);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expect(try result.verify(source));
            }
            {
                var st = ex.rational_presolve.Stats{};
                var result = try ex.rational_presolve.presolve(alloc, source, .{
                    .clock = .{ .context = clock, .now = cg.GuardedClock.now },
                    .max_time_ns = 50,
                }, &st);
                defer result.deinit();
                try std.testing.expectEqual(ex.rational_presolve.Status.unchanged, result.status);
                try std.testing.expectEqual(@as(usize, 0), st.rounds);
                try std.testing.expectEqual(@as(usize, 0), st.overflow_skips);
                try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
                try std.testing.expect(try result.verify(source));
            }
        }
    };
    try Runner.run(a, &m, &wrapped);
    try std.testing.checkAllAllocationFailures(a, Runner.run, .{ &m, &wrapped });
    try std.testing.expectEqual(@as(usize, 0), raw.ticks);

    // The public MILP integration also records the structural-stage budget stop,
    // even when WorkState's exact dyadic conversions would otherwise skip first.
    var c = StageClock{};
    var sol = try milp.solve(&m, .{
        .cuts = false,
        .exact_structural_presolve = true,
        .exact_structural_presolve_options = .{
            .clock = .{ .context = &c, .now = StageClock.now },
            .max_time_ns = 0,
        },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 1), sol.exact_structural_presolve_stats.stopped_budget);
    try std.testing.expectEqual(@as(usize, 1), c.ticks);
}
