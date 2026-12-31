const std = @import("std");
const eh = @import("exact_heuristic.zig");
const rb = @import("rational_basis.zig");
const model = @import("model.zig");
const milp = @import("milp.zig");
const R = rb.Rational;
const g = std.testing.allocator;

fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}

test "exact_heuristic.certify enforces zero-tolerance on bounds, rows, 1-ULP violations, integrality, and binary domain" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(3); // 0: b in {0, 1}
    _ = try m.addInteger(0, 5, 2); // 1: z in [0, 5]
    _ = try m.addVar(0, 10, 1); // 2: s continuous in [0, 10]
    m.variables.items[0].upper = 5; // widened binary bound: MUST still reject b = 2!
    _ = try m.addConstraint(&.{.{ .variable = 2, .coefficient = 3 }}, 1, model.inf); // 3*s >= 1
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 6);

    // 1. Valid exact binary64 point: b = 1, z = 2, s = 0.5 -> 3*0.5 = 1.5 >= 1, sum = 3.5 <= 6, obj = 3 + 4 + 0.5 = 7.5!
    var stats = eh.Stats{};
    var proof = try eh.certify(g, &m, &.{ 1, 2, 0.5 }, .{}, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expect(try proof.exact_objective.eql(q(15, 2)));
    try std.testing.expectEqual(@as(f64, 7.5), proof.objective);
    try std.testing.expectEqual(@as(f64, 7.5), proof.objective_lower_bound);

    // 2. 1-ULP row violation: 3 * (1.0 / 3.0) = 1 - 2^-54 < 1 in exact binary64! MUST reject!
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 1, 2, 1.0 / 3.0 }, .{}, &stats));
    // Adjacent upward binary64 float IS strictly >= 1/3 -> accepted!
    const s_up = std.math.nextAfter(f64, 1.0 / 3.0, model.inf);
    var p_up = try eh.certify(g, &m, &.{ 1, 2, s_up }, .{}, &stats);
    defer p_up.deinit();
    try std.testing.expect(try p_up.verify(&m));

    // 3. 1-ULP upper row violation (sum = nextAfter(6, +inf)).
    const s_over = std.math.nextAfter(f64, 3.0, model.inf);
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 1, 2, s_over }, .{}, &stats));

    // 4. 1-ULP variable bound violation (s < 0 by 1 ULP, z > 5 by 1 ULP).
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 0, 0, std.math.nextAfter(f64, 0.0, -1.0) }, .{}, &stats));
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 0, std.math.nextAfter(f64, 5.0, 6.0), 0.5 }, .{}, &stats));

    // 5. Binary out-of-{0, 1} despite widened variable bound [0, 5] -> MUST reject!
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 2, 0, 0.5 }, .{}, &stats));

    // 6. Fractional integer -> MUST reject!
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 1, 1.0 + 1e-15, 0.5 }, .{}, &stats));

    // 7. NaN / Inf -> MUST reject!
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 1, 2, std.math.nan(f64) }, .{}, &stats));
    try std.testing.expectError(error.InvalidCandidate, eh.certify(g, &m, &.{ 1, 2, model.inf }, .{}, &stats));

    // 8. Unrepresentable extreme dyadic (overflows i128 Rational) -> fails closed cleanly!
    m.variables.items[2].upper = model.inf;
    m.constraints.items[1].upper = model.inf;
    try std.testing.expectError(error.UnrepresentableDyadic, eh.certify(g, &m, &.{ 1, 2, 1e200 }, .{}, &stats));

    // 9. Nonlinear model rejected with error.NotLinear.
    try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
    try std.testing.expectError(error.NotLinear, eh.certify(g, &m, &.{ 1, 2, 0.5 }, .{}, &stats));
}

test "PrimalProof.verify rejects field-by-field tampering" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(3);
    _ = try m.addVar(0, 10, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 5 }, .{ .variable = 1, .coefficient = 1 } }, 4, model.inf);

    var proof = try eh.certify(g, &m, &.{ 1, 0 }, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // Tamper x[0] to violate constraint.
    proof.x[0] = 0;
    try std.testing.expect(!try proof.verify(&m));
    proof.x[0] = 1;

    // Tamper x_exact[0].
    proof.x_exact[0] = R.zero;
    try std.testing.expect(!try proof.verify(&m));
    proof.x_exact[0] = R.one;

    // Tamper exact_objective.
    proof.exact_objective = q(2, 1);
    try std.testing.expect(!try proof.verify(&m));
    proof.exact_objective = q(3, 1);

    // Tamper objective / objective_lower_bound.
    proof.objective = 2.999999999;
    try std.testing.expect(!try proof.verify(&m));
    proof.objective = 3.0;
    proof.objective_lower_bound = 3.0000001;
    try std.testing.expect(!try proof.verify(&m));
    proof.objective_lower_bound = 3.0;

    // Tamper live model.
    m.constraints.items[0].lower = 6;
    try std.testing.expect(!try proof.verify(&m));
    m.constraints.items[0].lower = 4;
    try std.testing.expect(try proof.verify(&m));
}

test "lock-guided rounding + residual LP + polish finds certified root incumbent on lot-sizing and unlocks exact_rc_fix" {
    // 6-period capacitated lot-sizing where naive rounding of root LP is INFEASIBLE,
    // while lock-guided rounding (`up_locks == 0` on setups y_t) + residual LP + 1-flip polish
    // immediately certifies a strong feasible incumbent at depth 0 and unlocks `exact_rc_fix`!
    const T = 6;
    const demand = [T]f64{ 14, 18, 12, 20, 15, 17 };
    const cap = [T]f64{ 40, 40, 40, 40, 40, 40 };
    const setup = [T]f64{ 60, 55, 65, 50, 70, 58 };
    var total_d: f64 = 0;
    for (demand) |d| total_d += d;

    var m = model.Model.init(g);
    defer m.deinit();
    for (0..T) |t| _ = try m.addBinary(setup[t]); // y_t
    for (0..T) |t| _ = try m.addVar(0, cap[t], 2); // q_t
    for (0..T) |_| _ = try m.addVar(0, total_d, 2); // s_t

    for (0..T) |t| {
        const y_t = t;
        const q_t = T + t;
        const s_t = 2 * T + t;
        _ = try m.addConstraint(&.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = y_t, .coefficient = -cap[t] } }, -model.inf, 0);
        if (t == 0) {
            _ = try m.addConstraint(&.{ .{ .variable = q_t, .coefficient = 1 }, .{ .variable = s_t, .coefficient = -1 } }, demand[t], demand[t]);
        } else {
            _ = try m.addConstraint(&.{
                .{ .variable = 2 * T + t - 1, .coefficient = 1 },
                .{ .variable = q_t, .coefficient = 1 },
                .{ .variable = s_t, .coefficient = -1 },
            }, demand[t], demand[t]);
        }
    }

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    try std.testing.expectEqual(.optimal, lp.status);

    // Naive rounded root LP is infeasible on this lot-sizing model!
    const naive = try g.dupe(f64, lp.x);
    defer g.free(naive);
    for (naive, m.variables.items) |*v, mv| if (mv.kind != .continuous) {
        v.* = @round(v.*);
    };
    try std.testing.expect(!milp.feasible(&m, naive, 0, true));

    // Exact primal heuristic finds a zero-tolerance certified PrimalProof right at root!
    var hstats = eh.Stats{};
    const maybe_proof = try eh.searchModel(g, &m, &lp, null, .{}, &hstats);
    try std.testing.expect(maybe_proof != null);
    var proof = maybe_proof.?;
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expect(milp.feasible(&m, proof.x, 0, true));
    try std.testing.expect(hstats.certified == 1);

    // End-to-end MILP with exact_primal_heuristic + exact_rc_fix (pump=0 to test heuristic directly!):
    var sol1 = try m.solveMilp(.{
        .threads = 1,
        .pump_iterations = 0,
        .exact_primal_heuristic = true,
        .exact_rc_fix = true,
        .exact_mir = true,
    });
    defer sol1.deinit();
    var sol4 = try m.solveMilp(.{
        .threads = 4,
        .pump_iterations = 0,
        .exact_primal_heuristic = true,
        .exact_rc_fix = true,
        .exact_mir = true,
    });
    defer sol4.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol1.status);
    try std.testing.expect(milp.feasible(&m, sol1.x, 0, true));
    try std.testing.expect(sol1.exact_heuristic_stats.admitted >= 1);
    // 1T == 4T bit-exact parity!
    try std.testing.expectEqual(sol1.nodes, sol4.nodes);
    try std.testing.expectEqual(@as(u64, @bitCast(sol1.objective)), @as(u64, @bitCast(sol4.objective)));
}

test "RINS and local-branching polish strictly improve a weak incumbent and return null at optimum" {
    // Multi-knapsack maximize (normalized min): 8 binaries.
    var m = model.Model.init(g);
    defer m.deinit();
    m.objective_sense = .maximize;
    const profits = [_]f64{ -10, -9, -8, -7, -6, -5, -4, -3 };
    const weights = [_]f64{ 5, 4, 4, 3, 3, 2, 2, 1 };
    var terms: [8]model.Term = undefined;
    for (0..8) |i| {
        _ = try m.addBinary(profits[i]);
        terms[i] = .{ .variable = i, .coefficient = weights[i] };
    }
    _ = try m.addConstraint(&terms, -model.inf, 11);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    // Weak incumbent: only item 7 selected (weight 1, obj = -3).
    const weak_inc = [_]f64{ 0, 0, 0, 0, 0, 0, 0, 1 };

    // 1. Test RINS polish alone (lock_rounding=false, repair_diving=false, local_branching=false):
    {
        var st = eh.Stats{};
        const maybe_p = try eh.searchModel(g, &m, &lp, &weak_inc, .{
            .lock_rounding = false,
            .repair_diving = false,
            .rins = true,
            .local_branching = false,
        }, &st);
        try std.testing.expect(maybe_p != null);
        var p = maybe_p.?;
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
        try std.testing.expectEqual(eh.Strategy.rins_polish, p.strategy);
        try std.testing.expect(p.objective < -3.0);
    }

    // 2. Test local-branching polish alone (rins=false):
    {
        var st = eh.Stats{};
        const maybe_p = try eh.searchModel(g, &m, &lp, &weak_inc, .{
            .lock_rounding = false,
            .repair_diving = false,
            .rins = false,
            .local_branching = true,
            .local_branching_k = 4,
        }, &st);
        try std.testing.expect(maybe_p != null);
        var p = maybe_p.?;
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
        try std.testing.expectEqual(eh.Strategy.local_branching, p.strategy);
        try std.testing.expect(p.objective < -3.0);
    }

    // 3. When incumbent is ALREADY globally optimal, search returns null cleanly!
    var opt = try m.solveMilp(.{});
    defer opt.deinit();
    const none = try eh.searchModel(g, &m, &lp, opt.x, .{}, null);
    try std.testing.expectEqual(@as(?eh.PrimalProof, null), none);
}

test "10-class Clock.now source-mutation matrix fails closed with error.SourceMutated on certify and search" {
    const MutCtx = struct {
        m: *model.Model,
        vec: []f64,
        kind: usize,
        ticks: i128 = 0,
        fired: bool = false,

        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (!self.fired and self.ticks == 2) {
                self.fired = true;
                switch (self.kind) {
                    0 => self.m.variables.items[0].upper = 2,
                    1 => self.m.variables.items[0].lower = -1,
                    2 => self.m.variables.items[0].cost = -99,
                    3 => self.m.variables.items[0].kind = .continuous,
                    4 => self.m.constraints.items[0].upper = 50,
                    5 => self.m.constraints.items[0].lower = -5,
                    6 => self.m.constraints.items[0].terms[0].coefficient = 2,
                    7 => self.m.objective_offset = 1,
                    8 => self.m.objective_sense = .maximize,
                    9 => self.vec[0] = if (self.vec[0] == 0) 1 else 0,
                    else => unreachable,
                }
            }
            return self.ticks * 1000;
        }
    };

    for (0..10) |kind| {
        // Test certify
        {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addBinary(-5);
            _ = try m.addBinary(-4);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 3 } }, -model.inf, 4);
            var cand = [_]f64{ 1, 0 };
            var ctx = MutCtx{ .m = &m, .vec = &cand, .kind = kind };
            var stats = eh.Stats{};
            try std.testing.expectError(error.SourceMutated, eh.certify(g, &m, &cand, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &stats));
            try std.testing.expect(stats.rejected_source >= 1);
        }
        // Test searchModel
        {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addBinary(-5);
            _ = try m.addBinary(-4);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 3 } }, -model.inf, 4);
            var lp = try m.solveLp(.{});
            defer lp.deinit();
            var inc = [_]f64{ 0, 1 };
            var ctx = MutCtx{ .m = &m, .vec = if (kind == 9) lp.x else &inc, .kind = kind };
            var stats = eh.Stats{};
            try std.testing.expectError(error.SourceMutated, eh.searchModel(g, &m, &lp, &inc, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &stats));
            try std.testing.expect(stats.rejected_source >= 1);
        }
    }
}

fn oomCase(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addVar(0, 5, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = -1 } }, -model.inf, 4);

    var cproof = try eh.certify(a, &m, &.{ 1, 0, 0 }, .{}, null);
    defer cproof.deinit();
    try std.testing.expect(try cproof.verify(&m));

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var stats = eh.Stats{};
    var maybe_p = try eh.searchModel(a, &m, &lp, null, .{
        .rins_max_nodes = 8,
        .local_branching_max_nodes = 8,
    }, &stats);
    if (maybe_p) |*p| {
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
    }
}

test "exact_heuristic exhaustive OOM safety" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCase, .{});
}

fn oomCaseN65(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    for (0..63) |_| _ = try m.addVar(0, 1, 0);
    _ = try m.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 } },
        -model.inf,
        3,
    );

    const cand = try a.alloc(f64, 65);
    defer a.free(cand);
    @memset(cand, 0);
    cand[0] = 1;

    var cp = try eh.certify(a, &m, cand, .{}, null);
    defer cp.deinit();
    try std.testing.expect(try cp.verify(&m));

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var stats = eh.Stats{};
    const maybe_p = try eh.searchModel(a, &m, &lp, null, .{
        .rins = false,
        .local_branching = false,
    }, &stats);
    if (maybe_p) |p_const| {
        var p = p_const;
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
    }
}

test "exact_heuristic n=65 exhaustive OOM safety (certify and searchModel)" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCaseN65, .{});
}

test "exact_heuristic.search rejects NaN and Inf in lp.x with error.InvalidSourceLp" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addBinary(-3);
    _ = try m.addBinary(-2);
    _ = try m.addConstraint(
        &.{
            .{ .variable = 0, .coefficient = 3 },
            .{ .variable = 1, .coefficient = 3 },
            .{ .variable = 2, .coefficient = 2 },
            .{ .variable = 3, .coefficient = 2 },
        },
        -model.inf,
        5,
    );

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const saved = lp.x[0];
    const inc = [_]f64{ 0, 0, 0, 1 };

    for ([_]f64{ std.math.nan(f64), model.inf, -model.inf }) |bad| {
        lp.x[0] = bad;
        defer lp.x[0] = saved;

        var s1 = eh.Stats{};
        try std.testing.expectError(error.InvalidSourceLp, eh.searchModel(g, &m, &lp, null, .{}, &s1));
        try std.testing.expectEqual(@as(usize, 1), s1.rejected_source);

        var s2 = eh.Stats{};
        try std.testing.expectError(error.InvalidSourceLp, eh.searchModel(g, &m, &lp, &inc, .{}, &s2));
        try std.testing.expectEqual(@as(usize, 1), s2.rejected_source);
    }
}
