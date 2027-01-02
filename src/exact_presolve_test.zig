const std = @import("std");
const testing = std.testing;
const model = @import("model.zig");
const cert = @import("certificate.zig");
const simplex = @import("simplex.zig");
const dual_simplex = @import("dual_simplex.zig");
const exact_presolve = @import("exact_presolve.zig");
const milp = @import("milp.zig");
const mps = @import("mps.zig");

const inf = model.inf;

fn buildRichPresolveLp(g: std.mem.Allocator) !model.Model {
    // Exercises: fixed var, empty row, singleton row (ineq + eq), chained doubleton equalities,
    // parallel/duplicate rows, dual-implied dominated column, and implied-free substitution.
    var m = model.Model.init(g);
    errdefer m.deinit();

    // x0 fixed at 2.0, cost 3.0 -> offset +6.0
    _ = try m.addVar(2.0, 2.0, 3.0);
    // x1 in [0, 10], cost -1.0 -> singleton row forces x1 <= 4.0
    _ = try m.addVar(0.0, 10.0, -1.0);
    // x2 in [0, 20], cost -2.0 -> doubleton eq: x2 - 2*x1 = 1 -> x2 = 2*x1 + 1
    _ = try m.addVar(0.0, 20.0, -2.0);
    // x3 in [0, 30], cost 0.5 -> doubleton eq: x3 - x2 = 2 -> x3 = x2 + 2
    _ = try m.addVar(0.0, 30.0, 0.5);
    // x4 in [0, 5], cost -3.0 -> coupled with x1 via parallel rows
    _ = try m.addVar(0.0, 5.0, -3.0);
    // x5 in [1, 8], cost +4.0 -> dominated column: only appears with +1 in <= row, cost > 0 => fixed at lo=1
    _ = try m.addVar(1.0, 8.0, 4.0);
    // x6 in [-10, 100], cost 0.25 -> implied-free var in equality x6 - x1 - x4 = 5 (since x1<=4, x4<=5 => x6 in [5, 14] strictly inside [-10, 100])
    _ = try m.addVar(-10.0, 100.0, 0.25);

    // Row 0: empty row 0 <= 0 <= 5 (redundant)
    _ = try m.addConstraint(&.{}, 0.0, 5.0);
    // Row 1: singleton row 2*x1 <= 8 -> x1 <= 4
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 2.0 }}, -inf, 8.0);
    // Row 2: doubleton equality x2 - 2*x1 = 1 (with x0 fixed term: x2 - 2*x1 + x0 = 3)
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = -2.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, 3.0, 3.0);
    // Row 3: doubleton equality x3 - x2 = 2
    _ = try m.addConstraint(&.{
        .{ .variable = 2, .coefficient = -1.0 },
        .{ .variable = 3, .coefficient = 1.0 },
    }, 2.0, 2.0);
    // Row 4: parallel row A: x1 + 2*x4 <= 10
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 1.0 },
        .{ .variable = 4, .coefficient = 2.0 },
    }, -inf, 10.0);
    // Row 5: parallel row B (tighter, negative factor -2): -2*x1 - 4*x4 >= -16  <=> x1 + 2*x4 <= 8
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = -2.0 },
        .{ .variable = 4, .coefficient = -4.0 },
    }, -16.0, inf);
    // Row 6: dominated column x5 in <= row: x1 + x4 + x5 <= 12
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 1.0 },
        .{ .variable = 4, .coefficient = 1.0 },
        .{ .variable = 5, .coefficient = 1.0 },
    }, -inf, 12.0);
    // Row 7: implied-free equality: x6 - x1 - x4 = 5
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = -1.0 },
        .{ .variable = 4, .coefficient = -1.0 },
        .{ .variable = 6, .coefficient = 1.0 },
    }, 5.0, 5.0);

    return m;
}

test "exact_presolve LP optimal: singleton, doubleton, parallel, dominated, implied-free certified postsolve" {
    const g = testing.allocator;
    var m = try buildRichPresolveLp(g);
    defer m.deinit();

    var pstats = exact_presolve.Stats{};
    var pre = try exact_presolve.presolve(g, &m, .{}, &pstats);
    defer pre.deinit();

    try testing.expectEqual(exact_presolve.Status.reduced, pre.status);
    try testing.expect(pstats.fixed_vars >= 1);
    try testing.expect(pstats.empty_rows >= 1);
    try testing.expect(pstats.singleton_rows >= 1);
    try testing.expect(pstats.doubleton_substitutions >= 1);
    try testing.expect(pstats.parallel_rows >= 1);
    try testing.expect(pstats.dual_fixed_cols >= 1);
    try testing.expect(pstats.implied_free_cols >= 1);
    try testing.expect(pstats.eliminated_vars >= 4);
    try testing.expect(pstats.eliminated_rows >= 5);
    try testing.expect(pre.reduced.variables.items.len < m.variables.items.len);
    try testing.expect(pre.reduced.constraints.items.len < m.constraints.items.len);

    // Solve with exact_presolve=true via dual_simplex and verify on ORIGINAL model!
    var st_pre = dual_simplex.Stats{};
    var sol_pre = try dual_simplex.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = true,
        .allow_cold_fallback = false,
    }, &st_pre);
    defer sol_pre.deinit();

    try testing.expectEqual(dual_simplex.Status.optimal, sol_pre.status);
    try testing.expect(st_pre.presolve_applied);
    try testing.expectEqual(@as(usize, 0), st_pre.presolve_fallbacks);
    try testing.expect(st_pre.presolve_eliminated_vars >= 4);
    try testing.expect(st_pre.presolve_eliminated_rows >= 5);
    try testing.expect(try sol_pre.verify(&m, 1e-6));
    try testing.expect(sol_pre.lp.verify(1e-6));

    // Compare against unpresolved dual_simplex & primal revised simplex!
    var st_raw = dual_simplex.Stats{};
    var sol_raw = try dual_simplex.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = false,
        .allow_cold_fallback = false,
    }, &st_raw);
    defer sol_raw.deinit();

    try testing.expectEqual(dual_simplex.Status.optimal, sol_raw.status);
    try testing.expect(!st_raw.presolve_applied);
    try testing.expectApproxEqAbs(sol_raw.objective, sol_pre.objective, 1e-9);
    try testing.expectApproxEqAbs(sol_raw.source_objective, sol_pre.source_objective, 1e-9);

    var sol_p = try m.solveLp(.{ .tolerance = 1e-8, .algorithm = .revised });
    defer sol_p.deinit();
    try testing.expectEqual(simplex.Status.optimal, sol_p.status);
    try testing.expectApproxEqAbs(sol_p.objective, sol_pre.objective, 1e-9);
}

test "exact_presolve LP maximize, non-zero offset, ranged rows, free & upper-only variables" {
    const g = testing.allocator;
    var m = model.Model.init(g);
    defer m.deinit();
    m.objective_sense = .maximize;
    m.objective_offset = 12.5;

    // x0 free, x1 upper-only (-inf, 4], x2 in [0, 6], x3 in [0, 10]
    _ = try m.addVar(-inf, inf, 2.0);
    _ = try m.addVar(-inf, 4.0, 3.0);
    _ = try m.addVar(0.0, 6.0, 5.0);
    _ = try m.addVar(0.0, 10.0, 1.0);

    // Doubleton equality linking free x0 and x2: x0 - 2*x2 = 1
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 2, .coefficient = -2.0 },
    }, 1.0, 1.0);
    // Ranged constraint on x1 + x2: 2 <= x1 + x2 <= 7
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 1.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, 2.0, 7.0);
    // Parallel duplicate ranged row: 2*x1 + 2*x2 in [2, 16] (dominated)
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = 2.0 },
    }, 2.0, 16.0);
    // Coupling with x3: x2 + x3 <= 9
    _ = try m.addConstraint(&.{
        .{ .variable = 2, .coefficient = 1.0 },
        .{ .variable = 3, .coefficient = 1.0 },
    }, -inf, 9.0);

    var st_pre = dual_simplex.Stats{};
    var sol_pre = try dual_simplex.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = true,
        .allow_cold_fallback = false,
    }, &st_pre);
    defer sol_pre.deinit();

    var sol_raw = try dual_simplex.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = false,
        .allow_cold_fallback = false,
    }, null);
    defer sol_raw.deinit();

    try testing.expectEqual(dual_simplex.Status.optimal, sol_pre.status);
    try testing.expectEqual(dual_simplex.Status.optimal, sol_raw.status);
    try testing.expect(st_pre.presolve_applied);
    try testing.expectEqual(@as(usize, 0), st_pre.presolve_fallbacks);
    try testing.expect(try sol_pre.verify(&m, 1e-6));
    try testing.expectApproxEqAbs(sol_raw.objective, sol_pre.objective, 1e-9);
    try testing.expectApproxEqAbs(sol_raw.source_objective, sol_pre.source_objective, 1e-9);
}

test "exact_presolve LP infeasible: parallel conflict, doubleton contradiction, and reduced-LP Farkas unwind" {
    const g = testing.allocator;

    // Case A: parallel row conflict detected directly in presolve -> certified Farkas on original!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 10.0, 1.0);
        _ = try m.addVar(0.0, 10.0, 2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 2.0 },
        }, -inf, 4.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 2.0 },
            .{ .variable = 1, .coefficient = 4.0 },
        }, 10.0, inf);

        var st = dual_simplex.Stats{};
        var sol = try dual_simplex.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .exact_presolve = true,
            .allow_cold_fallback = false,
        }, &st);
        defer sol.deinit();

        try testing.expectEqual(dual_simplex.Status.infeasible, sol.status);
        try testing.expect(st.presolve_applied);
        try testing.expectEqual(@as(usize, 0), st.presolve_fallbacks);
        try testing.expect(try sol.verify(&m, 1e-8));
        try testing.expect(sol.lp.verify(1e-8));
    }

    // Case B: doubleton substitution + reduced LP infeasible -> unwinds Farkas ray to original model!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 10.0, 1.0); // x0
        _ = try m.addVar(0.0, 10.0, 1.0); // x1
        _ = try m.addVar(0.0, 10.0, 1.0); // x2
        _ = try m.addVar(0.0, 10.0, 1.0); // x3

        // x3 = 2*x0 (doubleton equality)
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = -2.0 },
            .{ .variable = 3, .coefficient = 1.0 },
        }, 0.0, 0.0);
        // x0 + x1 + x2 <= 2
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
        }, -inf, 2.0);
        // x3 + 2*x1 + 2*x2 >= 6  (since x3=2*x0, this is 2*(x0+x1+x2) >= 6 => x0+x1+x2 >= 3!)
        _ = try m.addConstraint(&.{
            .{ .variable = 3, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 2.0 },
            .{ .variable = 2, .coefficient = 2.0 },
        }, 6.0, inf);

        var st = dual_simplex.Stats{};
        var sol = try dual_simplex.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .exact_presolve = true,
            .allow_cold_fallback = false,
        }, &st);
        defer sol.deinit();

        try testing.expectEqual(dual_simplex.Status.infeasible, sol.status);
        try testing.expect(st.presolve_applied);
        try testing.expectEqual(@as(usize, 0), st.presolve_fallbacks);
        try testing.expect(try sol.verify(&m, 1e-8));
        try testing.expect(sol.lp.verify(1e-8));
    }
}

test "exact_presolve LP unbounded: unwinds recession ray through doubleton substitution and certifies on original" {
    const g = testing.allocator;
    var m = model.Model.init(g);
    defer m.deinit();

    // x0 >= 0, x1 >= 0, x2 >= 0, x3 = 2 (fixed)
    _ = try m.addVar(0.0, inf, -1.0);
    _ = try m.addVar(0.0, inf, -2.0);
    _ = try m.addVar(0.0, inf, 0.5);
    _ = try m.addVar(2.0, 2.0, 1.0);

    // Doubleton eq: x2 - 2*x0 = 0 -> x2 = 2*x0
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = -2.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, 0.0, 0.0);
    // Constraint with x0, x1, x3: x0 - x1 + x3 <= 5 (unbounded as x0=t, x1=t, x2=2t)
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = -1.0 },
        .{ .variable = 3, .coefficient = 1.0 },
    }, -inf, 5.0);
    // Parallel duplicate: 2*x0 - 2*x1 + 2*x3 <= 20
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2.0 },
        .{ .variable = 1, .coefficient = -2.0 },
        .{ .variable = 3, .coefficient = 2.0 },
    }, -inf, 20.0);

    var st = dual_simplex.Stats{};
    var sol = try dual_simplex.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = true,
        .allow_cold_fallback = false,
    }, &st);
    defer sol.deinit();

    try testing.expectEqual(dual_simplex.Status.unbounded, sol.status);
    try testing.expect(st.presolve_applied);
    try testing.expectEqual(@as(usize, 0), st.presolve_fallbacks);
    try testing.expect(try sol.verify(&m, 1e-8));
    try testing.expect(sol.lp.verify(1e-8));
}

test "exact_presolve fail-closed: overflow, inexact dyadic substitution, non-linear, Clock.now mutation, and LP relaxation integrity" {
    const g = testing.allocator;

    // 1. Inexact rational (1/3) doubleton equality MUST NOT round silently -> skipped cleanly.
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 10.0, -1.0);
        _ = try m.addVar(0.0, 10.0, -2.0);
        // 3*x0 + 3*x1 = 1 -> neither x0 nor x1 has dyadic rhs 1/3!
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 3.0 },
            .{ .variable = 1, .coefficient = 3.0 },
        }, 1.0, 1.0);

        var pstats = exact_presolve.Stats{};
        var pre = try exact_presolve.presolve(g, &m, .{}, &pstats);
        defer pre.deinit();
        try testing.expect(pstats.inexact_skips >= 1);
        try testing.expectEqual(@as(usize, 0), pstats.doubleton_substitutions);

        // End-to-end dual_simplex still solves & certifies cleanly!
        var sol = try dual_simplex.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .exact_presolve = true,
        }, null);
        defer sol.deinit();
        try testing.expectEqual(dual_simplex.Status.optimal, sol.status);
        try testing.expect(try sol.verify(&m, 1e-6));
    }

    // 2. Huge exponent / i128 overflow fails closed safely without panic or wrong answer!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 10.0, -1.0);
        _ = try m.addVar(0.0, 10.0, -1.0);
        const huge = std.math.ldexp(@as(f64, 1.0), 200);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = huge },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -inf, huge * 2.0);

        var pstats = exact_presolve.Stats{};
        var pre = try exact_presolve.presolve(g, &m, .{}, &pstats);
        defer pre.deinit();
        try testing.expectEqual(exact_presolve.Status.unchanged, pre.status);
        try testing.expect(pstats.overflow_skips >= 1);
    }

    // 3. LP relaxation with integer variables: dual_simplex(exact_presolve=true) MUST solve continuous LP relaxation!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addInteger(0.0, 10.0, -1.0);
        _ = try m.addInteger(0.0, 10.0, -1.0);
        // Singleton: 2*x0 <= 3 -> continuous x0 <= 1.5, integer would round to x0 <= 1!
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2.0 }}, -inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -inf, 2.5);

        var sol_lp_pre = try dual_simplex.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .exact_presolve = true,
            .allow_cold_fallback = false,
        }, null);
        defer sol_lp_pre.deinit();
        try testing.expectEqual(dual_simplex.Status.optimal, sol_lp_pre.status);
        try testing.expectApproxEqAbs(@as(f64, -2.5), sol_lp_pre.objective, 1e-9);
        try testing.expect(try sol_lp_pre.verify(&m, 1e-6));
    }

    // 4. Transient Clock.now source mutation rejected with error.SourceMutated!
    {
        const MutCtx = struct {
            m: *model.Model,
            calls: usize = 0,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.calls += 1;
                if (self.calls == 2) {
                    self.m.variables.items[0].cost = -999.0;
                }
                return @intCast(self.calls * 1000);
            }
        };
        var m = try buildRichPresolveLp(g);
        defer m.deinit();
        var ctx = MutCtx{ .m = &m };
        try testing.expectError(error.SourceMutated, exact_presolve.presolve(g, &m, .{
            .clock = .{ .context = &ctx, .now = MutCtx.now },
            .max_time_ns = 1_000_000_000,
        }, null));
    }
}

test "exact_presolve MILP optimal & infeasible with zero-tolerance original verification" {
    const g = testing.allocator;

    // Optimal MILP with fixed var, singleton integer rounding, doubleton equality, and parallel row!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-5.0); // x0
        _ = try m.addBinary(-4.0); // x1
        _ = try m.addInteger(0.0, 10.0, -3.0); // x2
        _ = try m.addInteger(0.0, 20.0, -1.0); // x3 = 2*x2
        _ = try m.addVar(1.0, 1.0, 2.0); // x4 fixed = 1
        _ = try m.addVar(0.0, 5.0, 3.0); // x5 dominated -> 0

        // Singleton on integer x2: 2*x2 <= 3 => x2 <= 1 (exact integer floor!)
        _ = try m.addConstraint(&.{.{ .variable = 2, .coefficient = 2.0 }}, -inf, 3.0);
        // Doubleton eq: x3 - 2*x2 = 0
        _ = try m.addConstraint(&.{
            .{ .variable = 2, .coefficient = -2.0 },
            .{ .variable = 3, .coefficient = 1.0 },
        }, 0.0, 0.0);
        // Knapsack + fixed + dominated: 2*x0 + 2*x1 + x2 + x4 + x5 <= 4
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 2.0 },
            .{ .variable = 1, .coefficient = 2.0 },
            .{ .variable = 2, .coefficient = 1.0 },
            .{ .variable = 4, .coefficient = 1.0 },
            .{ .variable = 5, .coefficient = 1.0 },
        }, -inf, 4.0);
        // Parallel weaker row
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 4.0 },
            .{ .variable = 1, .coefficient = 4.0 },
            .{ .variable = 2, .coefficient = 2.0 },
            .{ .variable = 4, .coefficient = 2.0 },
            .{ .variable = 5, .coefficient = 2.0 },
        }, -inf, 12.0);

        var sol_pre = try milp.solve(&m, .{
            .tolerance = 1e-8,
            .exact_structural_presolve = true,
        });
        defer sol_pre.deinit();

        var sol_base = try milp.solve(&m, .{
            .tolerance = 1e-8,
            .exact_structural_presolve = false,
        });
        defer sol_base.deinit();

        try testing.expectEqual(milp.Status.optimal, sol_pre.status);
        try testing.expectEqual(milp.Status.optimal, sol_base.status);
        try testing.expect(sol_pre.exact_structural_presolve_stats.eliminated_vars >= 3);
        try testing.expectEqual(@as(usize, 0), sol_pre.exact_structural_presolve_stats.postsolve_fallbacks);
        try testing.expectApproxEqAbs(sol_base.objective, sol_pre.objective, 1e-9);
        try testing.expectEqual(@as(f64, 1.0), sol_pre.x[4]);
        try testing.expectEqual(@as(f64, 0.0), sol_pre.x[5]);
        try testing.expectEqual(2.0 * sol_pre.x[2], sol_pre.x[3]);
    }

    // Infeasible MILP caught purely by integer singleton rounding (1 <= 2*x0 <= 1 -> ceil(0.5)=1 > floor(0.5)=0!)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2.0 }}, 1.0, 1.0);

        var sol = try milp.solve(&m, .{
            .tolerance = 1e-8,
            .exact_structural_presolve = true,
        });
        defer sol.deinit();
        try testing.expectEqual(milp.Status.infeasible, sol.status);
        try testing.expectEqual(@as(usize, 0), sol.nodes);
        try testing.expect(sol.exact_structural_presolve_stats.infeasible_detected >= 1);
    }
}

test "exact_presolve exhaustive OOM: presolve, LP optimal/infeasible/unbounded postsolve, and MILP" {
    const Runner = struct {
        fn runLpOpt(g: std.mem.Allocator) !void {
            var m = try buildRichPresolveLp(g);
            defer m.deinit();
            var st = dual_simplex.Stats{};
            var sol = try dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .exact_presolve = true,
                .allow_cold_fallback = false,
            }, &st);
            defer sol.deinit();
            try testing.expectEqual(dual_simplex.Status.optimal, sol.status);
            try testing.expect(st.presolve_applied);
            try testing.expect(try sol.verify(&m, 1e-6));
        }

        fn runLpInf(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addVar(0.0, 10.0, 1.0);
            _ = try m.addVar(0.0, 10.0, 1.0);
            _ = try m.addVar(0.0, 10.0, 1.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = -2.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            }, 0.0, 0.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 1.0 },
            }, -inf, 2.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 2, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 2.0 },
            }, 6.0, inf);

            var sol = try dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .exact_presolve = true,
                .allow_cold_fallback = false,
            }, null);
            defer sol.deinit();
            try testing.expectEqual(dual_simplex.Status.infeasible, sol.status);
            try testing.expect(try sol.verify(&m, 1e-8));
        }

        fn runLpUnb(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addVar(0.0, inf, -1.0);
            _ = try m.addVar(0.0, inf, -2.0);
            _ = try m.addVar(0.0, inf, 0.5);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = -2.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            }, 0.0, 0.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = -1.0 },
            }, -inf, 5.0);

            var sol = try dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .exact_presolve = true,
                .allow_cold_fallback = false,
            }, null);
            defer sol.deinit();
            try testing.expectEqual(dual_simplex.Status.unbounded, sol.status);
            try testing.expect(try sol.verify(&m, 1e-8));
        }

        fn runMilp(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addBinary(-3.0);
            _ = try m.addInteger(0.0, 5.0, -2.0);
            _ = try m.addInteger(0.0, 10.0, -1.0);
            _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 2.0 }}, -inf, 3.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 1, .coefficient = -2.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            }, 0.0, 0.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 1.0 },
            }, -inf, 1.5);
            var sol = try milp.solve(&m, .{
                .tolerance = 1e-8,
                .exact_structural_presolve = true,
            });
            defer sol.deinit();
            try testing.expectEqual(milp.Status.optimal, sol.status);
        }
    };

    try testing.checkAllAllocationFailures(testing.allocator, Runner.runLpOpt, .{});
    try testing.checkAllAllocationFailures(testing.allocator, Runner.runLpInf, .{});
    try testing.checkAllAllocationFailures(testing.allocator, Runner.runLpUnb, .{});
    try testing.checkAllAllocationFailures(testing.allocator, Runner.runMilp, .{});
}

test "exact_presolve forcing rows and pairwise dominated columns certified postsolve + OOM" {
    const Runner = struct {
        fn run(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();

            // x0, x1 in [0, 5] forced to 0 by forcing row: x0 + 2*x1 <= 0!
            _ = try m.addVar(0.0, 5.0, -1.0);
            _ = try m.addVar(0.0, 5.0, -2.0);
            // x2 >= 0 (unbounded above, cost -3), x3 in [0, 10] (cost -1) with IDENTICAL column to x2
            // in an equality row + inequality row: cannot be dual-fixed alone, but x2 strictly dominates x3
            // (same column, c2 = -3 < c3 = -1, x2 has hi = +inf) => x3 forced to lo = 0!
            _ = try m.addVar(0.0, inf, -3.0);
            _ = try m.addVar(0.0, 10.0, -1.0);
            // x4 in [0, 4], cost -2.0
            _ = try m.addVar(0.0, 4.0, -2.0);

            // Row 0: forcing row x0 + 2*x1 <= 0
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 2.0 },
            }, -inf, 0.0);
            // Row 1: equality row x2 + x3 + x4 = 6
            _ = try m.addConstraint(&.{
                .{ .variable = 2, .coefficient = 1.0 },
                .{ .variable = 3, .coefficient = 1.0 },
                .{ .variable = 4, .coefficient = 1.0 },
            }, 6.0, 6.0);
            // Row 2: 2*x2 + 2*x3 - x4 <= 10
            _ = try m.addConstraint(&.{
                .{ .variable = 2, .coefficient = 2.0 },
                .{ .variable = 3, .coefficient = 2.0 },
                .{ .variable = 4, .coefficient = -1.0 },
            }, -inf, 10.0);

            var pstats = exact_presolve.Stats{};
            var pre = try exact_presolve.presolve(g, &m, .{}, &pstats);
            defer pre.deinit();
            try testing.expect(pstats.forcing_rows >= 1);
            try testing.expect(pstats.dominated_cols >= 1);

            var st = dual_simplex.Stats{};
            var sol = try dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .exact_presolve = true,
                .allow_cold_fallback = false,
            }, &st);
            defer sol.deinit();
            try testing.expectEqual(dual_simplex.Status.optimal, sol.status);
            try testing.expect(st.presolve_applied);
            try testing.expectEqual(@as(usize, 0), st.presolve_fallbacks);
            try testing.expect(try sol.verify(&m, 1e-6));
            // Optimal: x0=0, x1=0, x3=0, x4=2/3? Wait: x2+x4=6, 2*x2-x4<=10 => 3*x2<=16 => x2=16/3, x4=2/3 => -3*(16/3)-2*(2/3) = -16 - 4/3 = -52/3
            try testing.expectApproxEqAbs(@as(f64, -52.0 / 3.0), sol.objective, 1e-9);
        }
    };
    try Runner.run(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "exact_presolve v0.2.4 audit blocker 1: binary BV+PL clamping (Counterexamples 1A & 1B via Model and MPS)" {
    const g = testing.allocator;

    // Counterexample 1A (Model API): min x0 + 0*x1 s.t. x0 + x1 >= 2, x0 binary [0,1], x1 binary [0,+inf)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(1.0);
        const j1 = try m.addBinary(0.0);
        m.variables.items[j1].upper = inf;
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, 2.0, inf);

        var s_off = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = false });
        defer s_off.deinit();
        var s_on = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer s_on.deinit();

        try testing.expectEqual(milp.Status.optimal, s_off.status);
        try testing.expectEqual(milp.Status.optimal, s_on.status);
        try testing.expectApproxEqAbs(@as(f64, 1.0), s_on.objective, 1e-9);
        try testing.expectApproxEqAbs(s_off.objective, s_on.objective, 1e-9);
        try testing.expectEqual(@as(f64, 1.0), s_on.x[0]);
        try testing.expectEqual(@as(f64, 1.0), s_on.x[1]);
        try testing.expect(milp.feasible(&m, s_on.x, 0.0, true));
    }

    // Counterexample 1A (MPS BV + PL)
    {
        const mps_1a =
            \\NAME          CE1A
            \\ROWS
            \\ N  OBJ
            \\ G  R0
            \\COLUMNS
            \\    X0        OBJ                1
            \\    X0        R0                 1
            \\    X1        OBJ                0
            \\    X1        R0                 1
            \\RHS
            \\    RHS1      R0                 2
            \\BOUNDS
            \\ BV BND1      X0
            \\ BV BND1      X1
            \\ PL BND1      X1
            \\ENDATA
        ;
        var m = try mps.parse(g, mps_1a, ".mps");
        defer m.deinit();
        var s_off = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = false });
        defer s_off.deinit();
        var s_on = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer s_on.deinit();

        try testing.expectEqual(milp.Status.optimal, s_off.status);
        try testing.expectEqual(milp.Status.optimal, s_on.status);
        try testing.expectApproxEqAbs(@as(f64, 1.0), s_on.objective, 1e-9);
        try testing.expectApproxEqAbs(s_off.objective, s_on.objective, 1e-9);
        try testing.expect(milp.feasible(&m, s_on.x, 0.0, true));
    }

    // Counterexample 1B (Model API): min x0 + 0*x1 + 100*x2 + x3 s.t. x0+x1+x2 >= 2, x2+x3 >= 1, x1 binary [0,+inf)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(1.0);
        const j1 = try m.addBinary(0.0);
        m.variables.items[j1].upper = inf;
        _ = try m.addBinary(100.0);
        _ = try m.addBinary(1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
        }, 2.0, inf);
        _ = try m.addConstraint(&.{
            .{ .variable = 2, .coefficient = 1.0 },
            .{ .variable = 3, .coefficient = 1.0 },
        }, 1.0, inf);

        var s_off = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = false });
        defer s_off.deinit();
        var s_on = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer s_on.deinit();

        try testing.expectEqual(milp.Status.optimal, s_off.status);
        try testing.expectEqual(milp.Status.optimal, s_on.status);
        try testing.expectApproxEqAbs(@as(f64, 2.0), s_on.objective, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 2.0), s_on.best_bound, 1e-9);
        try testing.expectApproxEqAbs(s_off.objective, s_on.objective, 1e-9);
        try testing.expectEqual(@as(f64, 1.0), s_on.x[0]);
        try testing.expectEqual(@as(f64, 1.0), s_on.x[1]);
        try testing.expectEqual(@as(f64, 0.0), s_on.x[2]);
        try testing.expectEqual(@as(f64, 1.0), s_on.x[3]);
        try testing.expect(milp.feasible(&m, s_on.x, 0.0, true));
    }

    // Counterexample 1B (MPS BV + PL)
    {
        const mps_1b =
            \\NAME          CE1B
            \\ROWS
            \\ N  OBJ
            \\ G  R0
            \\ G  R1
            \\COLUMNS
            \\    X0        OBJ                1
            \\    X0        R0                 1
            \\    X1        OBJ                0
            \\    X1        R0                 1
            \\    X2        OBJ              100
            \\    X2        R0                 1
            \\    X2        R1                 1
            \\    X3        OBJ                1
            \\    X3        R1                 1
            \\RHS
            \\    RHS1      R0                 2
            \\    RHS1      R1                 1
            \\BOUNDS
            \\ BV BND1      X0
            \\ BV BND1      X1
            \\ PL BND1      X1
            \\ BV BND1      X2
            \\ BV BND1      X3
            \\ENDATA
        ;
        var m = try mps.parse(g, mps_1b, ".mps");
        defer m.deinit();
        var s_off = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = false });
        defer s_off.deinit();
        var s_on = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer s_on.deinit();

        try testing.expectEqual(milp.Status.optimal, s_off.status);
        try testing.expectEqual(milp.Status.optimal, s_on.status);
        try testing.expectApproxEqAbs(@as(f64, 2.0), s_on.objective, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 2.0), s_on.best_bound, 1e-9);
        try testing.expectApproxEqAbs(s_off.objective, s_on.objective, 1e-9);
        try testing.expect(milp.feasible(&m, s_on.x, 0.0, true));
    }
}

test "exact_presolve v0.2.4 audit blocker 2: MILP postsolve gap closure (Counterexample 2 at S=2^40, 2^60, 2^80)" {
    const g = testing.allocator;
    const tol: f64 = 1e-7;

    const specs = [_]struct { s_exp: i32, a_exp: i32 }{
        .{ .s_exp = 40, .a_exp = -30 },
        .{ .s_exp = 60, .a_exp = -50 },
        .{ .s_exp = 80, .a_exp = -70 },
    };

    for (specs) |sp| {
        const S = std.math.ldexp(@as(f64, 1.0), sp.s_exp);
        const a = std.math.ldexp(@as(f64, 1.0), sp.a_exp);

        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_offset = S;
        _ = try m.addVar(-10.0, inf, -3.0 * S); // y0 continuous
        _ = try m.addBinary(0.0); // y1
        _ = try m.addBinary(1.0); // y2
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 3.0 },
            .{ .variable = 1, .coefficient = 3.0 * a },
        }, -inf, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
        }, 1.0, 1.0);

        const res = milp.solve(&m, .{
            .tolerance = tol,
            .exact_structural_presolve = true,
        });
        if (res) |sol_val| {
            var sol = sol_val;
            defer sol.deinit();
            // Must NEVER return .optimal with an unclosed gap > tol!
            if (sol.status == .optimal) {
                try testing.expect(milp.feasible(&m, sol.x, 0.0, true));
                var gap = cert.Sum{};
                gap.add(sol.objective, 1.0);
                gap.add(-sol.best_bound, 1.0);
                gap.add(-tol, 1.0);
                try testing.expect(gap.nonPositive());
            }
        } else |err| {
            // Failing closed with UncertifiedSolution (matching solveCore on ill-scaled original) is sound.
            try testing.expect(err == error.UncertifiedSolution or err == error.UncertifiedRelaxationBound);
        }
    }
}

test "exact_presolve v0.2.4 audit secondary fixes: milp forces relax_integrality=false and integer-only infeas emits null Farkas + OOM" {
    const Runner = struct {
        fn run(g: std.mem.Allocator) !void {
            // Secondary 1: caller passes relax_integrality = true inside milp.Options.exact_structural_presolve_options;
            // milp.solve must defensively force relax_integrality = false!
            {
                var m = model.Model.init(g);
                defer m.deinit();
                _ = try m.addBinary(-3.0);
                _ = try m.addInteger(0.0, 5.0, -2.0);
                _ = try m.addInteger(0.0, 10.0, -1.0);
                _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 2.0 }}, -inf, 3.0);
                _ = try m.addConstraint(&.{
                    .{ .variable = 1, .coefficient = -2.0 },
                    .{ .variable = 2, .coefficient = 1.0 },
                }, 0.0, 0.0);
                _ = try m.addConstraint(&.{
                    .{ .variable = 0, .coefficient = 1.0 },
                    .{ .variable = 1, .coefficient = 1.0 },
                }, -inf, 1.5);

                var sol = try milp.solve(&m, .{
                    .tolerance = 1e-8,
                    .exact_structural_presolve = true,
                    .exact_structural_presolve_options = .{ .relax_integrality = true },
                });
                defer sol.deinit();
                try testing.expectEqual(milp.Status.optimal, sol.status);
                try testing.expectEqual(@as(usize, 0), sol.exact_structural_presolve_stats.postsolve_fallbacks);
                try testing.expect(milp.feasible(&m, sol.x, 0.0, true));
            }

            // Secondary 2: integer-rounded MILP contradiction (2*x0 >= 1, x0 + x1 <= 0.5) is LP-feasible at (0.5, 0)
            // -> exact_presolve must report .infeasible with infeas_farkas == null (never an LP-invalid Farkas vector!).
            {
                var m = model.Model.init(g);
                defer m.deinit();
                _ = try m.addInteger(0.0, 10.0, 1.0);
                _ = try m.addInteger(0.0, 10.0, 1.0);
                _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2.0 }}, 1.0, inf);
                _ = try m.addConstraint(&.{
                    .{ .variable = 0, .coefficient = 1.0 },
                    .{ .variable = 1, .coefficient = 1.0 },
                }, -inf, 0.5);

                var pre = try exact_presolve.presolve(g, &m, .{}, null);
                defer pre.deinit();
                try testing.expectEqual(exact_presolve.Status.infeasible, pre.status);
                try testing.expectEqual(@as(?[]f64, null), pre.infeas_farkas);

                // Meanwhile LP relaxation with relax_integrality=true stays feasible & optimal at (0.5, 0)!
                var sol_lp = try dual_simplex.solveLp(g, &m, .{
                    .tolerance = 1e-8,
                    .dual_tolerance = 1e-8,
                    .exact_presolve = true,
                    .allow_cold_fallback = false,
                }, null);
                defer sol_lp.deinit();
                try testing.expectEqual(dual_simplex.Status.optimal, sol_lp.status);
                try testing.expectApproxEqAbs(@as(f64, 0.5), sol_lp.objective, 1e-9);
                try testing.expect(try sol_lp.verify(&m, 1e-6));
            }
        }
    };
    try Runner.run(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}

test "exact_presolve v0.2.4 audit 7d03 A: non-OOM eliminateFixedVar inexact_skips / overflow_skips zero-leak" {
    const g = testing.allocator;

    // 1. Continuous LP & MILP: x0 = -1.0, x1 in [0, 10], x0 + x1 <= 2^54 -> shifted hi = 2^54 + 1 (inexact binary64!)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(-1.0, -1.0, 0.0);
        _ = try m.addVar(0.0, 10.0, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -inf, std.math.ldexp(@as(f64, 1.0), 54));

        var pstats = exact_presolve.Stats{};
        var pre = try exact_presolve.presolve(g, &m, .{}, &pstats);
        defer pre.deinit();
        try testing.expect(pstats.inexact_skips >= 1);

        var sol_lp = try dual_simplex.solveLp(g, &m, .{ .tolerance = 1e-8, .exact_presolve = true }, null);
        defer sol_lp.deinit();
        try testing.expectEqual(dual_simplex.Status.optimal, sol_lp.status);
        try testing.expect(try sol_lp.verify(&m, 1e-6));

        var sol_milp = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer sol_milp.deinit();
        try testing.expectEqual(milp.Status.optimal, sol_milp.status);
        try testing.expect(milp.feasible(&m, sol_milp.x, 0.0, true));
    }

    // 2. Integer + Binary MILP variant hitting inexact_skips in eliminateFixedVar
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addInteger(-1.0, -1.0, 0.0);
        _ = try m.addBinary(1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -inf, std.math.ldexp(@as(f64, 1.0), 54));

        var sol_milp = try milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = true });
        defer sol_milp.deinit();
        try testing.expectEqual(milp.Status.optimal, sol_milp.status);
        try testing.expect(milp.feasible(&m, sol_milp.x, 0.0, true));
    }
}

test "exact_presolve v0.2.4 audit 7d03 B: exhaustive OOM on eliminateFixedVar-first and Counterexample 1B" {
    const Runner = struct {
        fn runFixedFirst(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addVar(1.0, 1.0, 0.5);
            _ = try m.addBinary(-2.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 1.0 },
            }, -inf, 5.0);

            var pre = try exact_presolve.presolve(g, &m, .{}, null);
            defer pre.deinit();
            try testing.expectEqual(exact_presolve.Status.reduced, pre.status);

            var sol_lp = try dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .exact_presolve = true,
                .allow_cold_fallback = false,
            }, null);
            defer sol_lp.deinit();
            try testing.expectEqual(dual_simplex.Status.optimal, sol_lp.status);
            try testing.expect(try sol_lp.verify(&m, 1e-6));

            var sol_milp = try milp.solve(&m, .{
                .tolerance = 1e-8,
                .exact_structural_presolve = true,
            });
            defer sol_milp.deinit();
            try testing.expectEqual(milp.Status.optimal, sol_milp.status);
            try testing.expect(milp.feasible(&m, sol_milp.x, 0.0, true));
        }

        fn runCe1B(g: std.mem.Allocator) !void {
            var m = model.Model.init(g);
            defer m.deinit();
            _ = try m.addBinary(1.0);
            const j1 = try m.addBinary(0.0);
            m.variables.items[j1].upper = inf;
            _ = try m.addBinary(100.0);
            _ = try m.addBinary(1.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 1.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            }, 2.0, inf);
            _ = try m.addConstraint(&.{
                .{ .variable = 2, .coefficient = 1.0 },
                .{ .variable = 3, .coefficient = 1.0 },
            }, 1.0, inf);

            var sol = try milp.solve(&m, .{
                .tolerance = 1e-8,
                .exact_structural_presolve = true,
            });
            defer sol.deinit();
            try testing.expectEqual(milp.Status.optimal, sol.status);
            try testing.expectApproxEqAbs(@as(f64, 2.0), sol.objective, 1e-9);
            try testing.expect(milp.feasible(&m, sol.x, 0.0, true));
        }
    };

    try Runner.runFixedFirst(testing.allocator);
    try Runner.runCe1B(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, Runner.runFixedFirst, .{});
    try testing.checkAllAllocationFailures(testing.allocator, Runner.runCe1B, .{});
}
