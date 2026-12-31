const std = @import("std");
const ex = @import("root.zig");
const g = std.testing.allocator;

fn near(a: f64, b: f64, eps: f64) !void {
    try std.testing.expect(@abs(a - b) <= eps);
}

test "barrier solves boxed LP minimize and maximize with certified dual bound" {
    for ([_]ex.model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = ex.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        m.objective_offset = 5.0;
        _ = try m.addVar(0, 4, -3.0);
        _ = try m.addVar(0, 4, -2.0);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 6);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, 6);

        var stats = ex.barrier.Stats{};
        var sol = try ex.barrier.solveWithStats(g, &m, .{ .tolerance = 1e-9 }, &stats);
        defer sol.deinit();

        try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, &.{}, 1e-9));
        try near(sol.x[0], 2.0, 1e-7);
        try near(sol.x[1], 2.0, 1e-7);
        try near(sol.objective, -5.0, 1e-7);
        try std.testing.expect(sol.dual_bound <= -5.0 + 1e-12);
        try std.testing.expect(sol.dual_bound >= -5.0 - 1e-8);
        const expected_src_obj: f64 = if (sense == .minimize) -5.0 else 5.0;
        try near(sol.source_objective, expected_src_obj, 1e-7);
        if (sense == .minimize) {
            try std.testing.expect(sol.source_dual_bound <= -5.0 + 1e-12);
            try std.testing.expect(sol.source_dual_bound >= -5.0 - 1e-8);
        } else {
            try std.testing.expect(sol.source_dual_bound >= 5.0 - 1e-12);
            try std.testing.expect(sol.source_dual_bound <= 5.0 + 1e-8);
        }
        try std.testing.expectEqual(@as(usize, 1), stats.certified);
    }
}

test "barrier solves sparse coupled convex QP with equality and inequality constraints" {
    // min 0.5 * (2 x0^2 + 2 x0 x1 + 4 x1^2) - 3 x0 - 5 x1
    // s.t. x0 + x1 = 2, 0 <= x0 <= 2, 0 <= x1 <= 2.
    // Substitute x0 = 2 - x1:
    // f(x1) = (2 - x1)^2 + (2 - x1) x1 + 2 x1^2 - 3(2 - x1) - 5 x1
    //       = (4 - 4 x1 + x1^2) + (2 x1 - x1^2) + 2 x1^2 - 6 + 3 x1 - 5 x1
    //       = 2 x1^2 - 4 x1 - 2 => minimum at x1 = 1, x0 = 1, objective = -4!
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 2, -3);
    _ = try m.addVar(0, 2, -5);
    try m.setQuadratic(&.{
        .{ .row = 0, .col = 0, .value = 2 },
        .{ .row = 0, .col = 1, .value = 1 },
        .{ .row = 1, .col = 0, .value = 1 },
        .{ .row = 1, .col = 1, .value = 4 },
    });
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, 2, 2);

    var sol = try m.solveBarrier(.{ .tolerance = 1e-9 });
    defer sol.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, &.{}, 1e-9));
    try near(sol.x[0], 1.0, 1e-7);
    try near(sol.x[1], 1.0, 1e-7);
    try near(sol.objective, -4.0, 1e-7);
    try std.testing.expect(sol.dual_bound <= -4.0 + 1e-12);
    try std.testing.expect(sol.duality_gap <= 1e-9);
}

test "barrier solves 3D Model.cones Coulomb SOCP matching analytic optimum" {
    // Same multi-contact friction cone benchmark as tests.zig:386:
    // min sum_i (0.5 ||x_i||^2 - 2 x_{i,1}) s.t. sqrt(x_{i,1}^2 + x_{i,2}^2) <= 0.5 x_{i,0}.
    // Analytic optimum: x_{i,0} = 0.8, x_{i,1} = 0.4, x_{i,2} = 0, per-block obj = 0.5*(0.64+0.16) - 0.8 = -0.4.
    var m = ex.Model.init(g);
    defer m.deinit();
    var p: std.ArrayList(ex.sparse.Entry) = .empty;
    defer p.deinit(g);
    for (0..4) |i| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -2);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        try m.addSecondOrderCone(3 * i, 3 * i + 1, 3 * i + 2, 0.5);
        for (0..3) |j| try p.append(g, .{ .row = 3 * i + j, .col = 3 * i + j, .value = 1 });
    }
    try m.setQuadratic(p.items);

    var sol = try m.solveBarrier(.{ .tolerance = 1e-8 });
    defer sol.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, &.{}, 1e-8));
    for (0..4) |i| {
        try near(sol.x[3 * i], 0.8, 1e-6);
        try near(sol.x[3 * i + 1], 0.4, 1e-6);
        try near(sol.x[3 * i + 2], 0.0, 1e-6);
    }
    try near(sol.objective, -1.6, 1e-6);
    try std.testing.expect(sol.dual_bound <= -1.6 + 1e-11);
    try std.testing.expect(sol.certificate.?.exact_rational_certified);
}

test "barrier solves multi-dimensional standard SOC and rotated SOC (RSOCP)" {
    // 1) 5D standard SOC: min t - 3 x1 - 4 x2 - 12 x3 s.t. ||(x1, x2, x3, x4)||_2 <= t, t <= 2, x in [-5, 5].
    // Norm of (3, 4, 12, 0) is 13! At t = 2: (x1,x2,x3,x4) = 2 * (3,4,12,0)/13, objective = 2 - 2*13 = -24!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        const t = try m.addVar(0, 2, 1);
        const x1 = try m.addVar(-5, 5, -3);
        const x2 = try m.addVar(-5, 5, -4);
        const x3 = try m.addVar(-5, 5, -12);
        const x4 = try m.addVar(-5, 5, 0);
        const cones = [_]ex.barrier.ConicConstraint{
            .{ .kind = .second_order, .variables = &.{ t, x1, x2, x3, x4 } },
        };
        var sol = try m.solveBarrier(.{ .tolerance = 1e-8, .conic_constraints = &cones });
        defer sol.deinit();
        try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, &cones, 1e-8));
        try near(sol.x[t], 2.0, 1e-6);
        try near(sol.x[x1], 6.0 / 13.0, 1e-6);
        try near(sol.x[x2], 8.0 / 13.0, 1e-6);
        try near(sol.x[x3], 24.0 / 13.0, 1e-6);
        try near(sol.x[x4], 0.0, 1e-6);
        try near(sol.objective, -24.0, 1e-6);
        try std.testing.expect(sol.dual_bound <= -24.0 + 1e-11);
    }

    // 2) Rotated SOC (`2 u0 u1 >= u2^2 + u3^2, u0 >= 0, u1 >= 0`):
    // Geometric-mean / hyperbolic epigraph:
    // min u0 + u1 s.t. 2 u0 u1 >= 3^2 + 4^2 = 25 (via fixed/affine u2 = 3, u3 = 4), 0 <= u0, u1 <= 20!
    // By AM-GM, 2 u0 u1 >= 25 => u0 u1 >= 12.5 => min(u0 + u1) = 2 * sqrt(12.5) = sqrt(50) = 5 * sqrt(2) at u0 = u1 = 2.5 * sqrt(2)!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        const var_a = try m.addVar(0, 20, 1);
        const var_b = try m.addVar(0, 20, 1);
        const coords = [_]ex.barrier.AffineExpr{
            .{ .terms = &.{.{ .variable = var_a, .coefficient = 1.0 }} },
            .{ .terms = &.{.{ .variable = var_b, .coefficient = 1.0 }} },
            .{ .terms = &.{}, .offset = 3.0 },
            .{ .terms = &.{}, .offset = 4.0 },
        };
        const cones = [_]ex.barrier.ConicConstraint{
            .{ .kind = .rotated_second_order, .coords = &coords },
        };
        var sol = try m.solveBarrier(.{ .tolerance = 1e-8, .conic_constraints = &cones });
        defer sol.deinit();
        try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, &cones, 1e-8));
        const opt = @sqrt(50.0);
        try near(sol.x[var_a], 0.5 * opt, 1e-6);
        try near(sol.x[var_b], 0.5 * opt, 1e-6);
        try near(sol.objective, opt, 1e-7);
        try std.testing.expect(sol.dual_bound <= opt + 1e-12);
        try std.testing.expect(sol.certificate.?.exact_rational_certified);
    }
}

test "BarrierCertificate rejects nonconvex Q and 1-ULP primal/dual/cone tampering" {
    // 1. Nonconvex Q fails closed with error.NonConvex:
    {
        var bad = ex.Model.init(g);
        defer bad.deinit();
        _ = try bad.addVar(0, 1, -1);
        try bad.setQuadratic(&.{.{ .row = 0, .col = 0, .value = -1e-12 }});
        try std.testing.expectError(error.NonConvex, bad.solveBarrier(.{}));
    }

    // 2. Valid SOCP certificate tampered in dual cone, dual bound, primal point, or model:
    var m = ex.Model.init(g);
    defer m.deinit();
    const t = try m.addVar(0, 2, 1);
    const x1 = try m.addVar(-5, 5, -3);
    const x2 = try m.addVar(-5, 5, -4);
    const cones = [_]ex.barrier.ConicConstraint{
        .{ .kind = .second_order, .variables = &.{ t, x1, x2 } },
    };
    var sol = try m.solveBarrier(.{ .tolerance = 1e-8, .conic_constraints = &cones });
    defer sol.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, &cones, 1e-8));

    var cert_ptr = &sol.certificate.?;

    // Tamper 1: push dual cone head `s[0]` down by 2 ULPs below `||s[1..]||_2` -> MUST reject!
    const orig_s0 = cert_ptr.cone_duals[0].s[0];
    const tail_norm = @sqrt(cert_ptr.cone_duals[0].s[1] * cert_ptr.cone_duals[0].s[1] + cert_ptr.cone_duals[0].s[2] * cert_ptr.cone_duals[0].s[2]);
    cert_ptr.cone_duals[0].s[0] = std.math.nextAfter(f64, tail_norm, -ex.model.inf);
    try std.testing.expect(!(try cert_ptr.verify(&m, &cones, 1e-8)));
    cert_ptr.cone_duals[0].s[0] = orig_s0;
    try std.testing.expect(try cert_ptr.verify(&m, &cones, 1e-8));

    // Tamper 2: claim an over-optimistic `certified_dual_bound` (+1e-6 above proven bound) -> MUST reject!
    const orig_db = cert_ptr.certified_dual_bound;
    const orig_sdb = cert_ptr.source_dual_bound;
    cert_ptr.certified_dual_bound = orig_db + 1e-6;
    cert_ptr.source_dual_bound = orig_sdb + 1e-6;
    try std.testing.expect(!(try cert_ptr.verify(&m, &cones, 1e-8)));
    cert_ptr.certified_dual_bound = orig_db;
    cert_ptr.source_dual_bound = orig_sdb;

    // Tamper 3: negative bound dual -> MUST reject!
    const orig_zu = cert_ptr.z_upper[t];
    cert_ptr.z_upper[t] = -1e-16;
    try std.testing.expect(!(try cert_ptr.verify(&m, &cones, 1e-8)));
    cert_ptr.z_upper[t] = orig_zu;

    // Tamper 4: mutate model cost by 1 ULP -> `matches` & `verify` MUST reject!
    const orig_cost = m.variables.items[x1].cost;
    m.variables.items[x1].cost = std.math.nextAfter(f64, orig_cost, 0);
    try std.testing.expect(!cert_ptr.matches(&m, &cones));
    try std.testing.expect(!(try cert_ptr.verify(&m, &cones, 1e-8)));
    m.variables.items[x1].cost = orig_cost;
    try std.testing.expect(try cert_ptr.verify(&m, &cones, 1e-8));
}

test "barrier Clock.now callback source-mutation rejection" {
    const MutCtx = struct {
        target: *ex.Model,
        ticks: usize = 0,
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (self.ticks == 2) {
                self.target.variables.items[0].upper = 10.0;
            }
            return @intCast(self.ticks * 1000);
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 2, -1);
    var ctx = MutCtx{ .target = &m };
    try std.testing.expectError(error.SourceMutated, ex.barrier.solve(&m, .{
        .clock = .{ .context = &ctx, .now = MutCtx.now },
    }));
}

fn oomBarrierFull(a: std.mem.Allocator) !void {
    // Full convergence + `BarrierCertificate` construction & verification on QP + SOC + Rotated SOC!
    var m = ex.Model.init(a);
    defer m.deinit();
    for (0..6) |j| {
        _ = try m.addVar(0, 3, if (j % 2 == 0) -1.0 else 0.5);
    }
    try m.setQuadratic(&.{
        .{ .row = 0, .col = 0, .value = 1.0 },
        .{ .row = 3, .col = 3, .value = 1.0 },
    });
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 3, .coefficient = 1 } }, -ex.model.inf, 2.5);
    const cones = [_]ex.barrier.ConicConstraint{
        .{ .kind = .second_order, .variables = &.{ 0, 1, 2 } },
        .{ .kind = .rotated_second_order, .variables = &.{ 3, 4, 5 } },
    };
    var sol = try ex.barrier.solveWithStats(a, &m, .{ .tolerance = 1e-7, .conic_constraints = &cones }, null);
    defer sol.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, &cones, 1e-7));
}

fn oomBarrier65(a: std.mem.Allocator) !void {
    // n = 65: exercise equality constraints and free-variable curvature certification under OOM.
    var m = ex.Model.init(a);
    defer m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(a);
    for (0..65) |j| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, if (j == 0) -1.0 else 0.0);
        try q.append(a, .{ .row = j, .col = j, .value = 2.0 });
    }
    try m.setQuadratic(q.items);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 64, .coefficient = 1 } }, 1.0, 1.0);
    var sol = try ex.barrier.solveWithStats(a, &m, .{ .tolerance = 1e-6, .max_iterations = 12 }, null);
    defer sol.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, &.{}, 1e-6));
}

test "barrier exhaustive OOM safety for full SOC+RSOC and n=65 QP" {
    try std.testing.checkAllAllocationFailures(g, oomBarrierFull, .{});
    try std.testing.checkAllAllocationFailures(g, oomBarrier65, .{});
}

test "barrier free diagonal and coupled QP curvature bounds" {
    for ([_]bool{ false, true }) |coupled| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -1);
        if (coupled) {
            _ = try m.addVar(-ex.model.inf, ex.model.inf, -2);
            try m.setQuadratic(&.{
                .{ .row = 0, .col = 0, .value = 3 },
                .{ .row = 0, .col = 1, .value = 1 },
                .{ .row = 1, .col = 0, .value = 1 },
                .{ .row = 1, .col = 1, .value = 3 },
            });
        } else {
            try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 3 }});
        }
        var sol = try m.solveBarrier(.{ .tolerance = 1e-10 });
        defer sol.deinit();
        try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, &.{}, 1e-10));
        const optimum: f64 = if (coupled) -11.0 / 16.0 else -1.0 / 6.0;
        try near(sol.objective, optimum, 1e-10);
        try std.testing.expect(sol.dual_bound <= optimum);
    }
}

test "BarrierCertificate authenticates diagnostics and public Solution fields" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 2);
    var sol = try m.solveBarrier(.{});
    defer sol.deinit();
    var c = &sol.certificate.?;
    const gap = c.certified_duality_gap;
    c.certified_duality_gap = -1;
    try std.testing.expect(!(try c.verify(&m, &.{}, 1e-8)));
    c.certified_duality_gap = gap;
    const pv = c.max_primal_violation;
    c.max_primal_violation = -1;
    try std.testing.expect(!(try c.verify(&m, &.{}, 1e-8)));
    c.max_primal_violation = pv;
    const dr = c.max_dual_residual;
    c.max_dual_residual = -1;
    try std.testing.expect(!(try c.verify(&m, &.{}, 1e-8)));
    c.max_dual_residual = dr;
    const db = c.certified_dual_bound;
    const sdb = c.source_dual_bound;
    c.certified_dual_bound = std.math.nextAfter(f64, db, ex.model.inf);
    c.source_dual_bound = c.certified_dual_bound;
    try std.testing.expect(!(try c.verify(&m, &.{}, 1e-8)));
    c.certified_dual_bound = db;
    c.source_dual_bound = sdb;
    const x = sol.x[0];
    sol.x[0] = std.math.nextAfter(f64, x, ex.model.inf);
    try std.testing.expect(!(try sol.verify(&m, &.{}, 1e-8)));
    sol.x[0] = x;
    sol.objective += 1;
    try std.testing.expect(!(try sol.verify(&m, &.{}, 1e-8)));
    sol.objective = c.primal_objective;
    // Malformed matching source snapshots must fail closed, not index outside x.
    c.source.constraints.items[0].terms[0].variable = 1;
    m.constraints.items[0].terms[0].variable = 1;
    try std.testing.expect(!(try c.verify(&m, &.{}, 1e-8)));
    c.source.constraints.items[0].terms[0].variable = 0;
    m.constraints.items[0].terms[0].variable = 0;
    try std.testing.expect(try sol.verify(&m, &.{}, 1e-8));
}

test "barrier dual cone membership rejects nonfinite and one-ULP violations" {
    const check = ex.barrier.verifyDualConeExactOrOutward;
    try std.testing.expect(check(.second_order, &.{ 5, 3, 4 }));
    try std.testing.expect(!check(.second_order, &.{ std.math.nextAfter(f64, 5, 0), 3, 4 }));
    try std.testing.expect(check(.rotated_second_order, &.{ 1, 2, 2 }));
    try std.testing.expect(!check(.rotated_second_order, &.{ std.math.nextAfter(f64, 1, 0), 2, 2 }));
    try std.testing.expect(!check(.second_order, &.{ std.math.inf(f64), 0 }));
    try std.testing.expect(!check(.rotated_second_order, &.{ std.math.inf(f64), 0, 0 }));
    try std.testing.expect(!check(.second_order, &.{ std.math.nan(f64), 0 }));
    try std.testing.expect(!check(.second_order, &.{1}));
    const tiny: f64 = 0x1p-500;
    const huge: f64 = 0x1p500;
    for ([_]f64{ tiny, huge }) |scale| {
        try std.testing.expect(check(.second_order, &.{ 5 * scale, 3 * scale, 4 * scale }));
        try std.testing.expect(!check(.second_order, &.{ std.math.nextAfter(f64, 5 * scale, 0), 3 * scale, 4 * scale }));
    }
}

test "barrier handles empty and free zero-cost models" {
    for ([_]usize{ 0, 1 }) |n| {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..n) |_| _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        m.objective_offset = 7;
        _ = try m.addConstraint(&.{}, 0, 0);
        var sol = try m.solveBarrier(.{});
        defer sol.deinit();
        try std.testing.expectEqual(ex.barrier.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, &.{}, 1e-8));
        try std.testing.expectEqual(@as(f64, 7), sol.objective);
    }
}

test "barrier Clock.now rejects mutations on its last timing observation" {
    const Ctx = struct {
        target: *ex.Model,
        ticks: usize = 0,
        mutate_at: usize = std.math.maxInt(usize),
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (self.ticks == self.mutate_at) self.target.objective_offset += 1;
            return @intCast(self.ticks);
        }
    };
    for ([_]usize{ 0, 1 }) |n| {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..n) |_| _ = try m.addVar(0, 1, -1);
        var ctx = Ctx{ .target = &m };
        var stats = ex.barrier.Stats{};
        var sol = try ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &ctx, .now = Ctx.now },
        }, &stats);
        sol.deinit();
        const last_tick = ctx.ticks;
        ctx.ticks = 0;
        ctx.mutate_at = last_tick;
        try std.testing.expectError(error.SourceMutated, ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &ctx, .now = Ctx.now },
        }, &stats));
    }
}

test "barrier direct solve entrypoints latch transient Clock.now mutation restored on tick 2" {
    const TransientClock = struct {
        model: *ex.Model,
        scale_ptr: ?*f64 = null,
        mutate_at: usize = 1,
        restore_at: usize = 2,
        ticks: usize = 0,
        after_first: f64 = 0,
        after_second: f64 = 0,

        fn now(ptr: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.ticks += 1;
            if (c.ticks == c.mutate_at) {
                if (c.scale_ptr) |sp| {
                    sp.* += 0.5;
                    c.after_first = sp.*;
                } else {
                    c.model.variables.items[0].cost -= 1.0;
                    c.after_first = c.model.variables.items[0].cost;
                }
            }
            if (c.ticks == c.restore_at) {
                if (c.scale_ptr) |sp| {
                    sp.* -= 0.5;
                    c.after_second = sp.*;
                } else {
                    c.model.variables.items[0].cost += 1.0;
                    c.after_second = c.model.variables.items[0].cost;
                }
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

    // 1. Direct `barrier.solveWithStats` with `max_time_ns` (matches REPRO_CLOCK).
    {
        var clock = TransientClock{ .model = &m };
        var stats = ex.barrier.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_time_ns = 1000000,
        }, &stats));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -3), clock.after_first);
        try std.testing.expectEqual(@as(f64, -2), clock.after_second);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
        try std.testing.expectEqual(@as(usize, 0), stats.certified);
        try std.testing.expectEqual(@as(usize, 1), stats.rejected_source);
    }

    // 2. Direct `barrier.solve` and `Model.solveBarrier` with `max_time_ns == null`.
    {
        var clock = TransientClock{ .model = &m };
        try std.testing.expectError(error.SourceMutated, ex.barrier.solve(&m, .{
            .clock = .{ .context = &clock, .now = TransientClock.now },
        }));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);

        clock = .{ .model = &m };
        try std.testing.expectError(error.SourceMutated, m.solveBarrier(.{
            .clock = .{ .context = &clock, .now = TransientClock.now },
        }));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
    }

    // 3. Non-optimal (`iteration_limit`) exit still rejects transient mutation.
    {
        var clock = TransientClock{ .model = &m };
        var stats = ex.barrier.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_iterations = 0,
            .max_time_ns = 1000000,
        }, &stats));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
    }

    // 4. Late transient mutation around final verification (`v_start` mutates, `elapsed` restores).
    {
        var probe = TransientClock{ .model = &m, .mutate_at = std.math.maxInt(usize), .restore_at = std.math.maxInt(usize) };
        var stats = ex.barrier.Stats{};
        var clean = try ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &probe, .now = TransientClock.now },
        }, &stats);
        clean.deinit();
        try std.testing.expect(probe.ticks >= 2);

        var late = TransientClock{ .model = &m, .mutate_at = probe.ticks - 1, .restore_at = probe.ticks };
        var late_stats = ex.barrier.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.barrier.solveWithStats(g, &m, .{
            .clock = .{ .context = &late, .now = TransientClock.now },
        }, &late_stats));
        try std.testing.expectEqual(probe.ticks, late.ticks);
        try std.testing.expectEqual(@as(f64, -3), late.after_first);
        try std.testing.expectEqual(@as(f64, -2), late.after_second);
        try std.testing.expectEqual(@as(f64, -2), m.variables.items[0].cost);
        try std.testing.expectEqual(@as(usize, 0), late_stats.certified);
    }

    // 5. Transient mutation on borrowed `ConicConstraint.scales` restored on tick 2.
    {
        var cm = ex.Model.init(g);
        defer cm.deinit();
        const t = try cm.addVar(0, 2, 1);
        const x1 = try cm.addVar(-5, 5, -3);
        const x2 = try cm.addVar(-5, 5, -4);
        var scales = [_]f64{ 1.0, 1.0, 1.0 };
        const cones = [_]ex.barrier.ConicConstraint{
            .{ .kind = .second_order, .variables = &.{ t, x1, x2 }, .scales = &scales },
        };
        var clock = TransientClock{ .model = &cm, .scale_ptr = &scales[0] };
        var stats = ex.barrier.Stats{};
        try std.testing.expectError(error.SourceMutated, ex.barrier.solveWithStats(g, &cm, .{
            .conic_constraints = &cones,
            .clock = .{ .context = &clock, .now = TransientClock.now },
            .max_time_ns = 1000000,
        }, &stats));
        try std.testing.expect(clock.ticks >= 2);
        try std.testing.expectEqual(@as(f64, 1.5), clock.after_first);
        try std.testing.expectEqual(@as(f64, 1.0), clock.after_second);
        try std.testing.expectEqual(@as(f64, 1.0), scales[0]);
        try std.testing.expectEqual(@as(usize, 0), stats.certified);
    }
}
