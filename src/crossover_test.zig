const std = @import("std");
const ex = @import("root.zig");
const cx = ex.crossover;
const g = std.testing.allocator;

test "crossover converts interior multiple-optima barrier solution into exact basic vertex" {
    // Classic multiple-optima LP: min -(x0 + x1) s.t. x0 + x1 <= 2, 0 <= x0, x1 <= 2.
    // Interior-point barrier converges to the analytic center (1, 1) (strictly interior face!).
    // Crossover MUST push the superbasic variable to a genuine basic vertex ((2, 0) or (0, 2))
    // verified by untouched `src/certificate.zig` AND full-rank BasisCertificate!
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    var bar = try ex.barrier.solve(&m, .{ .tolerance = 1e-8 });
    defer bar.deinit();
    try std.testing.expectEqual(ex.barrier.Status.optimal, bar.status);
    // Analytic center has both coordinates strictly interior near 1.0:
    try std.testing.expect(bar.x[0] > 0.25 and bar.x[0] < 1.75);
    try std.testing.expect(bar.x[1] > 0.25 and bar.x[1] < 1.75);

    var stats = cx.Stats{};
    var sol = try cx.crossoverFromBarrier(g, &m, &bar, .{ .tolerance = 1e-8 }, &stats);
    defer sol.deinit();

    try std.testing.expectEqual(cx.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 1e-6));
    try std.testing.expect(sol.lp.verify(1e-6));
    try std.testing.expect(@abs(sol.objective - (-2.0)) < 1e-8);
    // Vertex property: one variable MUST be at bound 0 and the other at 2!
    const at_vertex = (@abs(sol.lp.x[0] - 2.0) < 1e-8 and @abs(sol.lp.x[1]) < 1e-8) or
        (@abs(sol.lp.x[0]) < 1e-8 and @abs(sol.lp.x[1] - 2.0) < 1e-8);
    try std.testing.expect(at_vertex);
    try std.testing.expect(stats.initial_superbasic >= 1);
    try std.testing.expect(stats.primal_pushes >= 1);
    try std.testing.expect(!stats.used_cold_fallback);
    try std.testing.expectEqual(@as(usize, 1), stats.certified);
    try std.testing.expect(sol.basis_certificate != null);
    for (sol.basis_certificate.?.column_class) |cc| {
        try std.testing.expect(cc != .superbasic);
    }
}

test "crossover handles free, fixed, shifted, maximize, ranged, and degenerate LPs" {
    // 1. Free variable + fixed variable + maximize + offset + equality + ranged row
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        m.objective_sense = .maximize;
        m.objective_offset = 10.0;
        const x0 = try m.addVar(-ex.model.inf, ex.model.inf, -2.0); // free
        const x1 = try m.addVar(1.5, 1.5, -1.0); // fixed at 1.5
        const x2 = try m.addVar(-ex.model.inf, 4.0, 3.0); // upper-only bounded
        const x3 = try m.addVar(-2.0, 5.0, -1.0); // shifted lower/upper
        _ = try m.addConstraint(&.{
            .{ .variable = x0, .coefficient = 1.0 },
            .{ .variable = x2, .coefficient = -1.0 },
        }, -3.0, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = x0, .coefficient = 1.0 },
            .{ .variable = x1, .coefficient = 1.0 },
            .{ .variable = x3, .coefficient = 1.0 },
        }, 4.0, 6.0);
        _ = try m.addConstraint(&.{
            .{ .variable = x2, .coefficient = 1.0 },
            .{ .variable = x3, .coefficient = 1.0 },
        }, 2.0, 2.0);

        var b_stats = ex.barrier.Stats{};
        var c_stats = cx.Stats{};
        var sol = try ex.barrier.solveLpWithCrossover(g, &m, .{ .tolerance = 1e-8 }, .{ .tolerance = 1e-8 }, &b_stats, &c_stats);
        defer sol.deinit();

        try std.testing.expectEqual(cx.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expectEqual(-sol.objective, sol.source_objective);

        // Compare objective against standalone simplex `m.solveLp`.
        var ref = try m.solveLp(.{ .tolerance = 1e-8 });
        defer ref.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, ref.status);
        try std.testing.expect(@abs(sol.objective - ref.objective) < 1e-7);
    }

    // 2. Degenerate Beale cycling LP (multiple active zero-slack constraints at origin)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        const costs = [_]f64{ -10.0, 57.0, 9.0, 24.0 };
        for (costs) |c| _ = try m.addVar(0.0, ex.model.inf, c);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 0.5 },
            .{ .variable = 1, .coefficient = -5.5 },
            .{ .variable = 2, .coefficient = -2.5 },
            .{ .variable = 3, .coefficient = 9.0 },
        }, -ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 0.5 },
            .{ .variable = 1, .coefficient = -1.5 },
            .{ .variable = 2, .coefficient = -0.5 },
            .{ .variable = 3, .coefficient = 1.0 },
        }, -ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);

        var sol = try cx.solveLpWithCrossover(g, &m, .{ .tolerance = 1e-8 }, .{ .tolerance = 1e-8 }, null, null);
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expect(@abs(sol.objective - (-1.0)) < 1e-7);
    }
}

test "crossover certifies infeasible and unbounded LPs with exact certificate.zig proofs" {
    // 1. Primal infeasible LP
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, 1.0);
        _ = try m.addVar(0.0, 2.0, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, 5.0, ex.model.inf);

        var sol = try ex.barrier.solveLpWithCrossover(g, &m, .{ .tolerance = 1e-8, .hsd = .auto }, .{ .tolerance = 1e-8 }, null, null);
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.infeasible, sol.status);
        try std.testing.expect(sol.basis_certificate == null);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(sol.lp.verify(1e-8));
    }

    // 2. Direct contradictory bounds (lower > upper)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(3.0, 1.0, 1.0);

        var sol = try cx.solveLpWithCrossover(g, &m, .{}, .{}, null, null);
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));
    }

    // 3. Unbounded LP with free variable
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, ex.model.inf, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = -1.0 },
        }, -ex.model.inf, 2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
        }, 0.0, ex.model.inf);

        var sol = try ex.barrier.solveLpWithCrossover(g, &m, .{ .tolerance = 1e-8, .hsd = .auto }, .{ .tolerance = 1e-8 }, null, null);
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.unbounded, sol.status);
        try std.testing.expect(sol.basis_certificate == null);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(sol.lp.verify(1e-8));
    }

    // 4. Primal + Dual infeasible LP -> MUST return .infeasible (never .unbounded!)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 1.0 }}, -ex.model.inf, -1.0);

        var sol = try cx.solveLpWithCrossover(g, &m, .{ .hsd = .auto }, .{}, null, null);
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));
    }
}

test "crossover rejects non-LP models, model mismatch, invalid options, and BasisCertificate forgeries" {
    // 1. Quadratic model rejected cleanly with error.NotLinear
    {
        var qp = ex.Model.init(g);
        defer qp.deinit();
        _ = try qp.addVar(0.0, 2.0, -1.0);
        try qp.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2.0 }});
        var bar = try ex.barrier.solve(&qp, .{});
        defer bar.deinit();
        try std.testing.expectError(error.NotLinear, cx.crossoverFromBarrier(g, &qp, &bar, .{}, null));
        try std.testing.expectError(error.NotLinear, cx.solveLpWithCrossover(g, &qp, .{}, .{}, null, null));
    }

    // 2. Conic model (Model.cones and barrier.Options.conic_constraints) rejected with error.NotLinear
    {
        var soc = ex.Model.init(g);
        defer soc.deinit();
        const a = try soc.addVar(0.0, 2.0, 1.0);
        const b = try soc.addVar(-1.0, 1.0, 0.0);
        const c = try soc.addVar(-1.0, 1.0, 0.0);
        try soc.addSecondOrderCone(a, b, c, 0.5);
        try std.testing.expectError(error.NotLinear, cx.solveLpWithCrossover(g, &soc, .{}, .{}, null, null));

        var lin = ex.Model.init(g);
        defer lin.deinit();
        _ = try lin.addVar(0.0, 2.0, 1.0);
        _ = try lin.addVar(-1.0, 1.0, 0.0);
        const extra = [_]ex.barrier.ConicConstraint{.{ .kind = .second_order, .variables = &.{ 0, 1 } }};
        try std.testing.expectError(error.NotLinear, cx.solveLpWithCrossover(g, &lin, .{ .conic_constraints = &extra }, .{}, null, null));
    }

    // 3. Mismatched barrier certificate rejected with error.ModelMismatch
    {
        var m1 = ex.Model.init(g);
        defer m1.deinit();
        _ = try m1.addVar(0.0, 2.0, -1.0);
        var m2 = ex.Model.init(g);
        defer m2.deinit();
        _ = try m2.addVar(0.0, 3.0, -1.0);

        var bar1 = try ex.barrier.solve(&m1, .{});
        defer bar1.deinit();
        try std.testing.expectError(error.ModelMismatch, cx.crossoverFromBarrier(g, &m2, &bar1, .{}, null));
    }

    // 4. BasisCertificate tampering / forgery rejection
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);

        var sol = try cx.solveLpWithCrossover(g, &m, .{}, .{}, null, null);
        defer sol.deinit();
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Tamper 1: mark a nonbasic column as superbasic -> MUST reject
        var bc = &sol.basis_certificate.?;
        for (bc.column_class) |*cc| {
            if (cc.* == .nonbasic_at_bound) {
                cc.* = .superbasic;
                try std.testing.expect(!(try sol.verify(&m, 1e-6)));
                cc.* = .nonbasic_at_bound;
                break;
            }
        }
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Tamper 2: duplicate basis column (rank-deficient basis) -> MUST reject
        if (bc.basis.len >= 2) {
            const orig_b1 = bc.basis[1];
            bc.basis[1] = bc.basis[0];
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            bc.basis[1] = orig_b1;
        }
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Tamper 3: drop basis_certificate on optimal -> MUST reject
        const saved_bc = sol.basis_certificate;
        sol.basis_certificate = null;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.basis_certificate = saved_bc;
        try std.testing.expect(try sol.verify(&m, 1e-6));
    }
}

test "crossover ClockGuard rejects transient tick-1/tick-2 mutations cleanly" {
    const TransientMutator = struct {
        model: *ex.Model,
        ticks: usize = 0,
        orig_cost: f64 = 0.0,

        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == 1) {
                self.orig_cost = self.model.variables.items[0].cost;
                self.model.variables.items[0].cost = self.orig_cost - 5.0;
            } else if (self.ticks == 2) {
                self.model.variables.items[0].cost = self.orig_cost;
            }
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };

    // 1. Direct crossoverFromBarrier transient mutation
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);

        var bar = try ex.barrier.solve(&m, .{});
        defer bar.deinit();

        var clk = TransientMutator{ .model = &m };
        var stats = cx.Stats{};
        try std.testing.expectError(error.SourceMutated, cx.crossoverFromBarrier(g, &m, &bar, .{
            .clock = .{ .context = &clk, .now = TransientMutator.now },
        }, &stats));
        try std.testing.expect(clk.ticks >= 2);
        try std.testing.expectEqual(@as(usize, 0), stats.certified);
        try std.testing.expect(stats.rejected_source >= 1);
    }

    // 2. Combined solveLpWithCrossover transient mutation
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);

        var clk = TransientMutator{ .model = &m };
        var c_stats = cx.Stats{};
        try std.testing.expectError(error.SourceMutated, cx.solveLpWithCrossover(g, &m, .{}, .{
            .clock = .{ .context = &clk, .now = TransientMutator.now },
        }, null, &c_stats));
        try std.testing.expect(clk.ticks >= 2);
        try std.testing.expectEqual(@as(usize, 0), c_stats.certified);
        try std.testing.expect(c_stats.rejected_source >= 1);
    }
}

fn oomCrossoverFromBarrierOptimal(a: std.mem.Allocator, m: *const ex.Model, bar: *const ex.barrier.Solution) !void {
    var sol = try cx.crossoverFromBarrier(a, m, bar, .{ .tolerance = 1e-7 }, null);
    defer sol.deinit();
    if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.TestUnexpectedResult;
}

fn oomCrossoverFromBarrierInfeasible(a: std.mem.Allocator, m: *const ex.Model, bar: *const ex.barrier.Solution) !void {
    var sol = try cx.crossoverFromBarrier(a, m, bar, .{ .tolerance = 1e-8 }, null);
    defer sol.deinit();
    if (sol.status != .infeasible or !(try sol.verify(m, 1e-8))) return error.TestUnexpectedResult;
}

fn oomCrossoverFromBarrierUnbounded(a: std.mem.Allocator, m: *const ex.Model, bar: *const ex.barrier.Solution) !void {
    var sol = try cx.crossoverFromBarrier(a, m, bar, .{ .tolerance = 1e-8 }, null);
    defer sol.deinit();
    if (sol.status != .unbounded or !(try sol.verify(m, 1e-8))) return error.TestUnexpectedResult;
}

fn oomSolveLpWithCrossoverTiny(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);
    var sol = try cx.solveLpWithCrossover(a, &m, .{ .tolerance = 1e-7, .hsd = .off }, .{ .tolerance = 1e-7 }, null, null);
    defer sol.deinit();
    if (sol.status != .optimal or !(try sol.verify(&m, 1e-5))) return error.TestUnexpectedResult;
}

test "crossover exhaustive OOM safety across optimal, infeasible, unbounded, and combined pipeline" {
    // 1. Optimal multiple-optima + free variable crossover (exercises superbasic push + sparse LU + verify)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.5);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = -1.0 },
        }, 0.0, 1.0);
        var bar = try ex.barrier.solve(&m, .{ .tolerance = 1e-7 });
        defer bar.deinit();
        try std.testing.checkAllAllocationFailures(g, oomCrossoverFromBarrierOptimal, .{ &m, &bar });
    }
    // 2. Infeasible LP crossover (exercises Farkas proof + cold fallback OOM paths)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 1.0, 1.0);
        _ = try m.addVar(0.0, 1.0, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, 3.0, ex.model.inf);
        var bar = try ex.barrier.solve(&m, .{ .tolerance = 1e-8, .hsd = .always });
        defer bar.deinit();
        try std.testing.checkAllAllocationFailures(g, oomCrossoverFromBarrierInfeasible, .{ &m, &bar });
    }
    // 3. Unbounded LP crossover (exercises recession ray proof + OOM paths)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, ex.model.inf, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = -1.0 },
        }, -ex.model.inf, 1.0);
        var bar = try ex.barrier.solve(&m, .{ .tolerance = 1e-8, .hsd = .always });
        defer bar.deinit();
        try std.testing.checkAllAllocationFailures(g, oomCrossoverFromBarrierUnbounded, .{ &m, &bar });
    }
    // 4. End-to-end barrier + crossover combined wrapper OOM check
    try std.testing.checkAllAllocationFailures(g, oomSolveLpWithCrossoverTiny, .{});
}

test "crossover scales cleanly to sparse LP (n=256) with zero cold fallback" {
    const n: usize = 256;
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try m.addVar(0.0, 2.0, c_j);
    }
    for (0..n / 2) |i| {
        const base = 2 * i;
        if (base + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 2.0 },
                .{ .variable = base + 2, .coefficient = 1.0 },
                .{ .variable = base + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and base + 1 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    var b_stats = ex.barrier.Stats{};
    var c_stats = cx.Stats{};
    var sol = try ex.barrier.solveLpWithCrossover(g, &m, .{
        .tolerance = 1e-7,
        .kkt_solver = .sparse_ldl,
        .hsd = .off,
    }, .{
        .tolerance = 1e-7,
    }, &b_stats, &c_stats);
    defer sol.deinit();

    try std.testing.expectEqual(cx.Status.optimal, sol.status);
    try std.testing.expect(!c_stats.used_cold_fallback);
    try std.testing.expect(try sol.verify(&m, 1e-5));
    try std.testing.expectEqual(@as(usize, 1), b_stats.sparse_symbolic_analyses);
}

test "crossover Solution.verify rejects interior non-vertex canonical.{a,b} tampering and inflated max_basis_residual" {
    // Reproduces the exact Blocker 1 exploit on the multiple-optima face LP:
    // min -(x0 + x1) s.t. x0 + x1 <= 2, 0 <= x0, x1 <= 2 (true vertices (2, 0) and (0, 2)).
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    var sol = try cx.solveLpWithCrossover(g, &m, .{ .tolerance = 1e-8 }, .{ .tolerance = 1e-8 }, null, null);
    defer sol.deinit();
    try std.testing.expectEqual(cx.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 1e-6));

    // Save genuine vertex fields so we can verify restoration between attacks.
    const orig_x = try g.dupe(f64, sol.lp.x);
    defer g.free(orig_x);
    const orig_px = try g.dupe(f64, sol.lp.proof.x);
    defer g.free(orig_px);
    const orig_a = try g.dupe(f64, sol.lp.canonical.a);
    defer g.free(orig_a);
    const orig_b = try g.dupe(f64, sol.lp.canonical.b);
    defer g.free(orig_b);
    var bc = &sol.basis_certificate.?;
    const orig_basis = try g.dupe(usize, bc.basis);
    defer g.free(orig_basis);
    const orig_cc = try g.dupe(cx.ColumnClass, bc.column_class);
    defer g.free(orig_cc);
    const orig_res = bc.max_basis_residual;

    // Attack 1: Forged max_basis_residual = 1e100 > tol and NaN -> MUST reject!
    bc.max_basis_residual = 1e100;
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
    bc.max_basis_residual = std.math.nan(f64);
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    bc.max_basis_residual = orig_res;
    try std.testing.expect(try sol.verify(&m, 1e-6));

    // Attack 2: Strictly interior analytic center (1.0, 1.0) with forged canonical.b[1] = 1.0
    // (row 0: x0 + x1 <= 2, row 1: x0 <= 2 -> forged x0 <= 1, row 2: x1 <= 2; basis = {0, 1, 4}).
    sol.lp.x[0] = 1.0;
    sol.lp.x[1] = 1.0;
    sol.lp.proof.x[0] = 1.0;
    sol.lp.proof.x[1] = 1.0;
    sol.lp.canonical.b[1] = 1.0;
    bc.basis[0] = 0;
    bc.basis[1] = 1;
    bc.basis[2] = 4;
    @memset(bc.column_class, .nonbasic_at_bound);
    bc.column_class[0] = .basic;
    bc.column_class[1] = .basic;
    bc.column_class[4] = .basic;
    bc.max_basis_residual = 0.0;
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    try std.testing.expect(!(try sol.verify(&m, 0.0)));

    // Attack 3: Tamper BOTH canonical.a[1, :] = [0, 1] and canonical.b[1] = 1.0 at interior (1.0, 1.0).
    sol.lp.canonical.a[1 * sol.lp.canonical.n + 0] = 0.0;
    sol.lp.canonical.a[1 * sol.lp.canonical.n + 1] = 1.0;
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    try std.testing.expect(!(try sol.verify(&m, 0.0)));

    // Restore original certified vertex -> verify returns true again!
    @memcpy(sol.lp.x, orig_x);
    @memcpy(sol.lp.proof.x, orig_px);
    @memcpy(sol.lp.canonical.a, orig_a);
    @memcpy(sol.lp.canonical.b, orig_b);
    @memcpy(bc.basis, orig_basis);
    @memcpy(bc.column_class, orig_cc);
    bc.max_basis_residual = orig_res;
    try std.testing.expect(try sol.verify(&m, 1e-6));
}

test "crossover solveLpWithCrossover honors distinct barrier and crossover clocks and guards both" {
    const PassiveClock = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };
    const TransientMutator = struct {
        model: *ex.Model,
        ticks: usize = 0,
        orig_cost: f64 = 0.0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == 1) {
                self.orig_cost = self.model.variables.items[0].cost;
                self.model.variables.items[0].cost = self.orig_cost - 3.0;
            } else if (self.ticks == 2) {
                self.model.variables.items[0].cost = self.orig_cost;
            }
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };

    // 1. Two distinct passive clocks -> BOTH MUST execute in their respective phases!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);

        var bar_clk = PassiveClock{};
        var cx_clk = PassiveClock{};
        var sol = try cx.solveLpWithCrossover(
            g,
            &m,
            .{ .tolerance = 1e-8, .clock = .{ .context = &bar_clk, .now = PassiveClock.now } },
            .{ .tolerance = 1e-8, .clock = .{ .context = &cx_clk, .now = PassiveClock.now } },
            null,
            null,
        );
        defer sol.deinit();
        try std.testing.expectEqual(cx.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expect(bar_clk.ticks > 0);
        try std.testing.expect(cx_clk.ticks > 0);
    }

    // 2. Transient mutation in barrier_opts.clock while crossover_opts.clock is passive -> error.SourceMutated!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);

        var bar_mut = TransientMutator{ .model = &m };
        var cx_clk = PassiveClock{};
        var c_stats = cx.Stats{};
        try std.testing.expectError(error.SourceMutated, cx.solveLpWithCrossover(
            g,
            &m,
            .{ .tolerance = 1e-8, .clock = .{ .context = &bar_mut, .now = TransientMutator.now } },
            .{ .tolerance = 1e-8, .clock = .{ .context = &cx_clk, .now = PassiveClock.now } },
            null,
            &c_stats,
        ));
        try std.testing.expect(bar_mut.ticks >= 2);
        try std.testing.expectEqual(@as(usize, 0), c_stats.certified);
        try std.testing.expect(c_stats.rejected_source >= 1);
    }

    // 3. Transient mutation in crossover_opts.clock while barrier_opts.clock is passive -> error.SourceMutated!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);

        var bar_clk = PassiveClock{};
        var cx_mut = TransientMutator{ .model = &m };
        var c_stats = cx.Stats{};
        try std.testing.expectError(error.SourceMutated, cx.solveLpWithCrossover(
            g,
            &m,
            .{ .tolerance = 1e-8, .clock = .{ .context = &bar_clk, .now = PassiveClock.now } },
            .{ .tolerance = 1e-8, .clock = .{ .context = &cx_mut, .now = TransientMutator.now } },
            null,
            &c_stats,
        ));
        try std.testing.expect(bar_clk.ticks > 0);
        try std.testing.expect(cx_mut.ticks >= 2);
        try std.testing.expectEqual(@as(usize, 0), c_stats.certified);
        try std.testing.expect(c_stats.rejected_source >= 1);
    }
}

test "crossover sanitizes non-finite Inf/NaN primal and dual seeds cleanly" {
    // 1. Standard bounded LP with NaN/+Inf/-Inf primal and dual seeds + overflowed x_orig - v.lower!
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(-10.0, 2.0, -1.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    // 1e308 - (-10.0) stays finite ~1e308 while (x_ext + 1e-14) / 1e-12 overflows to +Inf -> clamped cleanly!
    const x_bad = [_]f64{ std.math.floatMax(f64), std.math.nan(f64) };
    const y_lo_bad = [_]f64{std.math.nan(f64)};
    const y_hi_bad = [_]f64{std.math.inf(f64)};
    const z_lo_bad = [_]f64{ std.math.inf(f64), std.math.nan(f64) };
    const z_hi_bad = [_]f64{ -std.math.inf(f64), std.math.inf(f64) };

    var sol = try cx.crossoverFromPoint(
        g,
        &m,
        &x_bad,
        &y_lo_bad,
        &y_hi_bad,
        &z_lo_bad,
        &z_hi_bad,
        .{ .tolerance = 1e-8 },
        null,
    );
    defer sol.deinit();
    try std.testing.expectEqual(cx.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 1e-6));
    try std.testing.expect(@abs(sol.objective - (-2.0)) < 1e-7);

    // 2. Overflowed difference xv - v.lower == +Inf with moderate finite lower bound (1e308 - (-1e308) == +Inf
    //    when variable is unbounded above and uncoupled from any 1e308-scale constraint).
    var m2 = ex.Model.init(g);
    defer m2.deinit();
    _ = try m2.addVar(-1e308, ex.model.inf, 1.0);
    _ = try m2.addVar(0.0, 2.0, -1.0);
    _ = try m2.addConstraint(&.{.{ .variable = 1, .coefficient = 1.0 }}, -ex.model.inf, 1.5);
    const x2 = [_]f64{ 1e308, std.math.inf(f64) }; // xv - v.lower == +Inf -> sanitized to 0.0!
    var sol2 = try cx.crossoverFromPoint(g, &m2, &x2, &y_lo_bad, &y_hi_bad, &z_lo_bad, &z_hi_bad, .{ .tolerance = 1e-8 }, null);
    defer sol2.deinit();
    try std.testing.expectEqual(cx.Status.optimal, sol2.status);
    try std.testing.expect(try sol2.verify(&m2, 1e-6));
    try std.testing.expectEqual(@as(f64, -1e308), sol2.lp.x[0]);
    try std.testing.expect(@abs(sol2.lp.x[1] - 1.5) < 1e-8);
}

fn oomDualClockPipelineAndVerify(a: std.mem.Allocator) !void {
    const PassiveClock = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);
    var bar_clk = PassiveClock{};
    var cx_clk = PassiveClock{};
    var sol = try cx.solveLpWithCrossover(
        a,
        &m,
        .{ .tolerance = 1e-7, .hsd = .off, .clock = .{ .context = &bar_clk, .now = PassiveClock.now } },
        .{ .tolerance = 1e-7, .clock = .{ .context = &cx_clk, .now = PassiveClock.now } },
        null,
        null,
    );
    defer sol.deinit();
    if (sol.status != .optimal or !(try sol.verify(&m, 1e-5))) return error.TestUnexpectedResult;
    if (bar_clk.ticks == 0 or cx_clk.ticks == 0) return error.TestUnexpectedResult;
}

test "crossover exhaustive OOM safety for dual-clock pipeline and canonical-recomputing Solution.verify" {
    try std.testing.checkAllAllocationFailures(g, oomDualClockPipelineAndVerify, .{});
}
