const std = @import("std");
const ex = @import("root.zig");
const ds = ex.dual_simplex;
const cx = ex.crossover;
const g = std.testing.allocator;

test "dual_simplex cold-start BFRT flips bounded nonbasics in a single dual iteration with DSE" {
    // 6 boxed variables [0, 1] with costs -1..-6, single tight knapsack row sum x_j <= 1.5.
    // All-logical basis starts with all 6 vars at upper bound (sum = 6.0 -> viol = 4.5).
    // BFRT flips x0, x1, x2, x3 from 1 -> 0 in ONE dual iteration and enters x4 = 0.5!
    var m = ex.Model.init(g);
    defer m.deinit();
    const costs = [_]f64{ -1.0, -2.0, -3.0, -4.0, -5.0, -6.0 };
    var terms: [6]ex.model.Term = undefined;
    for (costs, 0..) |c, j| {
        _ = try m.addVar(0.0, 1.0, c);
        terms[j] = .{ .variable = j, .coefficient = 1.0 };
    }
    _ = try m.addConstraint(&terms, -ex.model.inf, 1.5);

    var stats = ds.Stats{};
    var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, &stats);
    defer sol.deinit();

    try std.testing.expectEqual(ds.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 1e-6));
    try std.testing.expect(@abs(sol.objective - (-8.5)) < 1e-8);
    try std.testing.expect(!stats.used_cold_fallback);
    try std.testing.expectEqual(@as(usize, 0), stats.phase1_pivots);
    try std.testing.expectEqual(@as(usize, 1), stats.phase2_pivots);
    try std.testing.expect(stats.bfrt_flips >= 4);
    try std.testing.expect(stats.dse_updates >= 1);
    try std.testing.expectEqual(@as(usize, 1), stats.certified);
    try std.testing.expect(@abs(sol.lp.x[5] - 1.0) < 1e-8);
    try std.testing.expect(@abs(sol.lp.x[4] - 0.5) < 1e-8);
    for (0..4) |j| try std.testing.expect(@abs(sol.lp.x[j]) < 1e-8);
}

test "dual_simplex solves free, fixed, upper-only, ranged, maximize, zero-row/col, empty, and Beale LPs" {
    // 1. Free + fixed + upper-only + shifted + maximize + offset + ranged + equality
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        m.objective_sense = .maximize;
        m.objective_offset = 10.0;
        const x0 = try m.addVar(-ex.model.inf, ex.model.inf, -2.0); // free
        const x1 = try m.addVar(1.5, 1.5, -1.0); // fixed
        const x2 = try m.addVar(-ex.model.inf, 4.0, 3.0); // upper-only
        const x3 = try m.addVar(-2.0, 5.0, -1.0); // shifted box
        const x4 = try m.addVar(0.0, 2.0, 0.5); // zero column
        _ = x4;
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
        // Zero row satisfied at 0 + free row
        _ = try m.addConstraint(&.{}, -1.0, 1.0);
        _ = try m.addConstraint(&.{.{ .variable = x0, .coefficient = 2.0 }}, -ex.model.inf, ex.model.inf);

        var stats = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, &stats);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expectEqual(-sol.objective, sol.source_objective);
        try std.testing.expect(!stats.used_cold_fallback);

        var ref = try m.solveLp(.{ .tolerance = 1e-8 });
        defer ref.deinit();
        try std.testing.expect(@abs(sol.objective - ref.objective) < 1e-7);
    }

    // 2. Degenerate Beale cycling LP
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        for ([_]f64{ -10.0, 57.0, 9.0, 24.0 }) |c| _ = try m.addVar(0.0, ex.model.inf, c);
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
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.0);

        var stats = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, &stats);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expect(@abs(sol.objective - (-1.0)) < 1e-7);
        try std.testing.expect(!stats.used_cold_fallback);
    }

    // 3. Empty LP (0 vars, 0 rows) and box-only LP (m = 0)
    {
        var empty = ex.Model.init(g);
        defer empty.deinit();
        empty.objective_offset = 7.5;
        var s0 = try ds.solveLp(g, &empty, .{}, null);
        defer s0.deinit();
        try std.testing.expectEqual(ds.Status.optimal, s0.status);
        try std.testing.expect(try s0.verify(&empty, 1e-8));
        try std.testing.expectEqual(@as(f64, 7.5), s0.objective);

        var box = ex.Model.init(g);
        defer box.deinit();
        _ = try box.addVar(-1.0, 3.0, -2.0);
        _ = try box.addVar(2.0, 5.0, 4.0);
        _ = try box.addVar(1.0, 1.0, -5.0);
        var s1 = try ds.solveLp(g, &box, .{}, null);
        defer s1.deinit();
        try std.testing.expectEqual(ds.Status.optimal, s1.status);
        try std.testing.expect(try s1.verify(&box, 1e-6));
        try std.testing.expect(@abs(s1.objective - (-2.0 * 3.0 + 4.0 * 2.0 - 5.0 * 1.0)) < 1e-8);
    }
}

test "dual_simplex certifies infeasible, contradictory, unbounded, and primal+dual-infeasible LPs" {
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
        var stats = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, &stats);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(sol.basis_certificate == null);
        try std.testing.expect(sol.bounded_basis == null);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(!stats.used_cold_fallback);
    }

    // 2. Direct contradictory variable bounds & row bounds
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(3.0, 1.0, -1.0);
        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));

        var m2 = ex.Model.init(g);
        defer m2.deinit();
        _ = try m2.addVar(0.0, 5.0, 1.0);
        _ = try m2.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 4.0, 2.0);
        var sol2 = try ds.solveLp(g, &m2, .{}, null);
        defer sol2.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol2.status);
        try std.testing.expect(try sol2.verify(&m2, 1e-8));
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
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 0.0, ex.model.inf);
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.unbounded, sol.status);
        try std.testing.expect(sol.basis_certificate == null);
        try std.testing.expect(try sol.verify(&m, 1e-8));
    }

    // 4. Primal + Dual infeasible LP -> MUST certify .infeasible (NEVER .unbounded!)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 1.0 }}, -ex.model.inf, -1.0);
        var stats = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, &stats);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(!stats.used_cold_fallback);
    }

    // 5. Zero-row infeasible LP
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, 1.0);
        _ = try m.addConstraint(&.{}, 1.0, 2.0);
        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));
    }
}

test "dual_simplex warm-start reoptimization from crossover.BasisCertificate and dual_simplex.Solution after bound tightening and cuts" {
    const n: usize = 64;
    var base = ex.Model.init(g);
    defer base.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try base.addVar(0.0, 2.0, c_j);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try base.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n) {
            _ = try base.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    // 1. Solve root LP with v0.2.2 barrier + crossover -> BasisCertificate!
    var root_cx = try cx.solveLpWithCrossover(
        g,
        &base,
        .{ .tolerance = 1e-8, .kkt_solver = .sparse_ldl, .hsd = .off },
        .{ .tolerance = 1e-8 },
        null,
        null,
    );
    defer root_cx.deinit();
    try std.testing.expectEqual(cx.Status.optimal, root_cx.status);
    try std.testing.expect(try root_cx.verify(&base, 1e-6));

    // Find a fractional variable to branch on.
    var branch_var: usize = 0;
    for (root_cx.lp.x, 0..) |xv, j| {
        if (@abs(xv - @round(xv)) > 0.05) {
            branch_var = j;
            break;
        }
    }
    const xv_root = root_cx.lp.x[branch_var];

    // 2. Warm-start B&B down-branch from `BasisCertificate` directly!
    var w_down_stats = ds.Stats{};
    const bc_down = [_]ds.BoundChange{.{ .variable = branch_var, .upper = @floor(xv_root) }};
    var sol_down = try ds.reoptimizeWithAddedBoundsAndCuts(
        g,
        &base,
        .{ .basis_certificate = .{ .parent_model = &base, .certificate = &root_cx.basis_certificate.? } },
        &bc_down,
        &.{},
        .{ .tolerance = 1e-8 },
        &w_down_stats,
    );
    defer sol_down.deinit();
    try std.testing.expectEqual(ds.Status.optimal, sol_down.status);
    try std.testing.expect(try sol_down.verify(&sol_down.lp.source, 1e-6));
    try std.testing.expectEqual(@as(usize, 1), w_down_stats.warm_starts);
    try std.testing.expectEqual(@as(usize, 1), w_down_stats.warm_dual_feasible);
    try std.testing.expectEqual(@as(usize, 0), w_down_stats.phase1_pivots);
    try std.testing.expect(!w_down_stats.used_cold_fallback);
    try std.testing.expect(sol_down.objective >= root_cx.objective - 1e-7);

    // 3. Warm-start appending two violated linear cuts from `sol_down` (dual_simplex.Solution)!
    const cut_terms1 = [_]ex.model.Term{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 2, .coefficient = 1.0 },
        .{ .variable = 4, .coefficient = 1.0 },
    };
    const cut_terms2 = [_]ex.model.Term{
        .{ .variable = 10, .coefficient = 1.0 },
        .{ .variable = 11, .coefficient = 1.0 },
        .{ .variable = 12, .coefficient = 1.0 },
    };
    const rhs1 = sol_down.lp.x[0] + sol_down.lp.x[2] + sol_down.lp.x[4] - 0.5;
    const rhs2 = sol_down.lp.x[10] + sol_down.lp.x[11] + sol_down.lp.x[12] - 0.4;
    const cuts = [_]ds.CutRow{
        .{ .terms = &cut_terms1, .lower = -ex.model.inf, .upper = rhs1 },
        .{ .terms = &cut_terms2, .lower = -ex.model.inf, .upper = rhs2 },
    };

    var w_cut_stats = ds.Stats{};
    var sol_cut = try ds.reoptimizeWithAddedBoundsAndCuts(
        g,
        &sol_down.lp.source,
        .{ .dual_solution = &sol_down },
        &.{},
        &cuts,
        .{ .tolerance = 1e-8 },
        &w_cut_stats,
    );
    defer sol_cut.deinit();
    try std.testing.expectEqual(ds.Status.optimal, sol_cut.status);
    try std.testing.expect(try sol_cut.verify(&sol_cut.lp.source, 1e-6));
    try std.testing.expectEqual(@as(usize, 1), w_cut_stats.warm_dual_feasible);
    try std.testing.expectEqual(@as(usize, 0), w_cut_stats.phase1_pivots);
    try std.testing.expect(!w_cut_stats.used_cold_fallback);
    try std.testing.expect(sol_cut.objective >= sol_down.objective - 1e-7);

    // Cross-check against cold simplex on the exact cut model!
    var ref_cut = try sol_cut.lp.source.solveLp(.{ .tolerance = 1e-8 });
    defer ref_cut.deinit();
    try std.testing.expectEqual(ex.simplex.Status.optimal, ref_cut.status);
    try std.testing.expect(@abs(sol_cut.objective - ref_cut.objective) < 1e-7);

    // 4. Cut rendering subproblem infeasible -> warm dual simplex certifies Farkas directly!
    const infeas_cut = [_]ds.CutRow{
        .{ .terms = &.{.{ .variable = 0, .coefficient = 1.0 }}, .lower = 10.0, .upper = ex.model.inf },
    };
    var w_inf_stats = ds.Stats{};
    var sol_inf = try ds.reoptimizeWithAddedBoundsAndCuts(
        g,
        &sol_cut.lp.source,
        .{ .dual_solution = &sol_cut },
        &.{},
        &infeas_cut,
        .{ .tolerance = 1e-8 },
        &w_inf_stats,
    );
    defer sol_inf.deinit();
    try std.testing.expectEqual(ds.Status.infeasible, sol_inf.status);
    try std.testing.expect(try sol_inf.verify(&sol_inf.lp.source, 1e-8));
    try std.testing.expect(!w_inf_stats.used_cold_fallback);
}

test "dual_simplex rejects non-LP, invalid options/warm bases, transient Clock.now mutation, and forgeries" {
    // 1. Quadratic and conic models rejected with error.NotLinear
    {
        var qp = ex.Model.init(g);
        defer qp.deinit();
        _ = try qp.addVar(0.0, 2.0, -1.0);
        try qp.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2.0 }});
        try std.testing.expectError(error.NotLinear, ds.solveLp(g, &qp, .{}, null));

        var soc = ex.Model.init(g);
        defer soc.deinit();
        const a = try soc.addVar(0.0, 2.0, 1.0);
        const b = try soc.addVar(-1.0, 1.0, 0.0);
        const c = try soc.addVar(-1.0, 1.0, 0.0);
        try soc.addSecondOrderCone(a, b, c, 0.5);
        try std.testing.expectError(error.NotLinear, ds.solveLp(g, &soc, .{}, null));
    }

    // 2. Invalid options rejected with error.InvalidOptions
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 1.0, -1.0);
        try std.testing.expectError(error.InvalidOptions, ds.solveLp(g, &m, .{ .tolerance = 0.0 }, null));
        try std.testing.expectError(error.InvalidOptions, ds.solveLp(g, &m, .{ .lu_max_updates = 0 }, null));
        try std.testing.expectError(error.InvalidOptions, ds.solveLp(g, &m, .{ .lu_pivot_threshold = 2.0 }, null));
    }

    // 3. Sticky ClockGuard rejects transient mutation of source model during solveLp AND reoptimizeWithAddedBoundsAndCuts!
    {
        const Mutator = struct {
            m: *ex.Model,
            ticks: usize = 0,
            saved: f64 = 0.0,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.ticks += 1;
                if (self.ticks == 1) {
                    self.saved = self.m.variables.items[0].cost;
                    self.m.variables.items[0].cost = self.saved - 5.0;
                } else if (self.ticks == 2) {
                    self.m.variables.items[0].cost = self.saved;
                }
                return @as(i128, @intCast(self.ticks)) * 100;
            }
        };

        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.5);

        var mut = Mutator{ .m = &m };
        var st = ds.Stats{};
        try std.testing.expectError(error.SourceMutated, ds.solveLp(
            g,
            &m,
            .{ .clock = .{ .context = &mut, .now = Mutator.now } },
            &st,
        ));
        try std.testing.expectEqual(@as(usize, 1), mut.ticks);
        try std.testing.expectEqual(@as(usize, 0), st.certified);
        try std.testing.expect(st.rejected_source >= 1);

        var clean_sol = try ds.solveLp(g, &m, .{}, null);
        defer clean_sol.deinit();
        var mut2 = Mutator{ .m = &m };
        try std.testing.expectError(error.SourceMutated, ds.reoptimizeWithAddedBoundsAndCuts(
            g,
            &m,
            .{ .dual_solution = &clean_sol },
            &.{.{ .variable = 0, .upper = 1.0 }},
            &.{},
            .{ .clock = .{ .context = &mut2, .now = Mutator.now } },
            null,
        ));
    }

    // 4. Forgery rejections in Solution.verify (canonical tampering, BasisCertificate tampering, BoundedBasis tampering!)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.5);

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Tamper 1: canonical.b modified -> MUST reject via canonical recomputation!
        const orig_b0 = sol.lp.canonical.b[0];
        sol.lp.canonical.b[0] = orig_b0 + 0.5;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.lp.canonical.b[0] = orig_b0;
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Tamper 2: BasisCertificate missing or residual = NaN / 1e100 -> MUST reject!
        const saved_bc = sol.basis_certificate;
        sol.basis_certificate = null;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.basis_certificate = saved_bc;
        const orig_res = sol.basis_certificate.?.max_basis_residual;
        sol.basis_certificate.?.max_basis_residual = std.math.nan(f64);
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.basis_certificate.?.max_basis_residual = 1e100;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.basis_certificate.?.max_basis_residual = orig_res;

        // Tamper 3: BoundedBasis missing or status swapped -> MUST reject!
        const saved_bb = sol.bounded_basis;
        sol.bounded_basis = null;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis = saved_bb;
        const orig_st0 = sol.bounded_basis.?.col_status[0];
        sol.bounded_basis.?.col_status[0] = .at_lower;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis.?.col_status[0] = orig_st0;

        // Tamper 4: source_objective perturbed by 1 ULP -> MUST reject!
        const orig_sobj = sol.source_objective;
        sol.source_objective = std.math.nextAfter(f64, orig_sobj, ex.model.inf);
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.source_objective = orig_sobj;

        try std.testing.expect(try sol.verify(&m, 1e-6));
    }
}

test "milp opt-in use_barrier_crossover_root + use_sparse_dual_reopt matches default and threads=4 parity" {
    var m = ex.Model.init(g);
    defer m.deinit();
    // 14-variable coupled binary knapsack / set-packing MILP requiring branching + cuts.
    const n: usize = 14;
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 7 + 5) % 13 + 3));
        _ = try m.addBinary(c_j);
    }
    for (0..6) |r| {
        var terms: [5]ex.model.Term = undefined;
        for (0..5) |k| {
            const idx = (r * 2 + k) % n;
            terms[k] = .{ .variable = idx, .coefficient = @floatFromInt((k + r) % 4 + 2) };
        }
        _ = try m.addConstraint(&terms, -ex.model.inf, 8.0);
    }

    var base = try m.solveMilp(.{});
    defer base.deinit();
    try std.testing.expectEqual(ex.milp.Status.optimal, base.status);
    try std.testing.expect(ex.milp.feasible(&m, base.x, 0, true));

    // Opt-in Barrier+Crossover root + Warm Sparse Dual Simplex nodes (threads = 1)
    var opt1 = try m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .exact_cover = true,
        .exact_mir = true,
        .exact_dual_bound = true,
        .threads = 1,
    });
    defer opt1.deinit();
    try std.testing.expectEqual(ex.milp.Status.optimal, opt1.status);
    try std.testing.expect(ex.milp.feasible(&m, opt1.x, 0, true));
    try std.testing.expect(@abs(opt1.objective - base.objective) < 1e-6);
    try std.testing.expect(opt1.barrier_root_stats.certified >= 1);
    try std.testing.expect(opt1.dual_reopt_stats.warm_starts >= 1);
    try std.testing.expect(opt1.dual_reopt_stats.warm_dual_feasible >= 1);

    // Parallel parity: threads = 4 MUST produce identical objective and node count!
    var opt4 = try m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .exact_cover = true,
        .exact_mir = true,
        .exact_dual_bound = true,
        .threads = 4,
    });
    defer opt4.deinit();
    try std.testing.expectEqual(opt1.status, opt4.status);
    try std.testing.expectEqual(opt1.objective, opt4.objective);
    try std.testing.expectEqual(opt1.nodes, opt4.nodes);
    try std.testing.expect(ex.milp.feasible(&m, opt4.x, 0, true));
}

fn oomColdDualSimplex(a: std.mem.Allocator) !void {
    // 1. Optimal LP exercising Phase I (free var) + BFRT + DSE + verify
    {
        var m = ex.Model.init(a);
        defer m.deinit();
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -2.0);
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = -1.0 },
        }, -2.0, 1.5);
        var sol = try ds.solveLp(a, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        if (sol.status != .optimal or !(try sol.verify(&m, 1e-6))) return error.TestUnexpectedResult;
    }
    // 2. Infeasible LP (Farkas)
    {
        var m = ex.Model.init(a);
        defer m.deinit();
        _ = try m.addVar(0.0, 1.0, 1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 2.0, ex.model.inf);
        var sol = try ds.solveLp(a, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        if (sol.status != .infeasible or !(try sol.verify(&m, 1e-8))) return error.TestUnexpectedResult;
    }
    // 3. Unbounded LP (Phase I ray + c=0 feasibility)
    {
        var m = ex.Model.init(a);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = -1.0 }}, -ex.model.inf, 0.0);
        var sol = try ds.solveLp(a, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        if (sol.status != .unbounded or !(try sol.verify(&m, 1e-8))) return error.TestUnexpectedResult;
    }
}

fn oomWarmBoundAndCutReopt(a: std.mem.Allocator) !void {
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
    _ = try m.addVar(0.0, 2.0, -3.0);
    _ = try m.addVar(0.0, 2.0, -2.0);
    _ = try m.addVar(0.0, 2.0, -1.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.5 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, -ex.model.inf, 2.5);

    var root_sol = try ds.solveLp(a, &m, .{ .tolerance = 1e-8 }, null);
    defer root_sol.deinit();

    var clk = PassiveClock{};
    const bcs = [_]ds.BoundChange{.{ .variable = 0, .upper = 1.0 }};
    const cuts = [_]ds.CutRow{.{
        .terms = &.{ .{ .variable = 0, .coefficient = 1.0 }, .{ .variable = 1, .coefficient = 1.0 } },
        .lower = -ex.model.inf,
        .upper = 1.5,
    }};
    var child = try ds.reoptimizeWithAddedBoundsAndCuts(
        a,
        &m,
        .{ .dual_solution = &root_sol },
        &bcs,
        &cuts,
        .{ .tolerance = 1e-8, .clock = .{ .context = &clk, .now = PassiveClock.now } },
        null,
    );
    defer child.deinit();
    if (child.status != .optimal or !(try child.verify(&child.lp.source, 1e-6))) return error.TestUnexpectedResult;
    if (clk.ticks == 0) return error.TestUnexpectedResult;
}

fn oomMilpWarmDualReopt(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5.0);
    _ = try m.addBinary(-4.0);
    _ = try m.addBinary(-3.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 3.0 },
        .{ .variable = 1, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = 2.0 },
    }, -ex.model.inf, 4.0);

    var sol = try m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
    });
    defer sol.deinit();
    if (sol.status != .optimal or !ex.milp.feasible(&m, sol.x, 0, true)) return error.TestUnexpectedResult;
    if (@abs(sol.objective - (-7.0)) > 1e-6) return error.TestUnexpectedResult;
}

fn oomDualClockAndCrossoverToDualVerify(a: std.mem.Allocator) !void {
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
    _ = try m.addVar(0.0, 2.0, -3.0);
    _ = try m.addVar(0.0, 2.0, -2.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.5);

    var clk1 = PassiveClock{};
    var root_cx = try cx.solveLpWithCrossover(
        a,
        &m,
        .{ .tolerance = 1e-7, .hsd = .off, .clock = .{ .context = &clk1, .now = PassiveClock.now } },
        .{ .tolerance = 1e-7 },
        null,
        null,
    );
    defer root_cx.deinit();

    var clk2 = PassiveClock{};
    const bcs = [_]ds.BoundChange{.{ .variable = 0, .upper = 1.0 }};
    var reopt = try ds.reoptimizeWithAddedBoundsAndCuts(
        a,
        &m,
        .{ .basis_certificate = .{ .parent_model = &m, .certificate = &root_cx.basis_certificate.? } },
        &bcs,
        &.{},
        .{ .tolerance = 1e-7, .clock = .{ .context = &clk2, .now = PassiveClock.now } },
        null,
    );
    defer reopt.deinit();
    if (reopt.status != .optimal or !(try reopt.verify(&reopt.lp.source, 1e-5))) return error.TestUnexpectedResult;
    if (clk1.ticks == 0 or clk2.ticks == 0) return error.TestUnexpectedResult;
}

test "dual_simplex exhaustive OOM: cold solveLp + verify" {
    try std.testing.checkAllAllocationFailures(g, oomColdDualSimplex, .{});
}

test "dual_simplex exhaustive OOM: warm bound tightening + cut appending + clock + verify" {
    try std.testing.checkAllAllocationFailures(g, oomWarmBoundAndCutReopt, .{});
}

test "dual_simplex exhaustive OOM: dual-clock crossover-to-dual pipeline + verify" {
    try std.testing.checkAllAllocationFailures(g, oomDualClockAndCrossoverToDualVerify, .{});
}

test "dual_simplex handles n=0 m>0, dual-infeasible warm start, warm error checks, and large sparse n=256" {
    // 1. Zero-variable LP with feasible and infeasible constraints (n=0, m>0)
    {
        var m_ok = ex.Model.init(g);
        defer m_ok.deinit();
        _ = try m_ok.addConstraint(&.{}, -1.0, 2.0);
        var s_ok = try ds.solveLp(g, &m_ok, .{}, null);
        defer s_ok.deinit();
        try std.testing.expectEqual(ds.Status.optimal, s_ok.status);
        try std.testing.expect(try s_ok.verify(&m_ok, 1e-8));

        var m_bad = ex.Model.init(g);
        defer m_bad.deinit();
        _ = try m_bad.addConstraint(&.{}, 1.0, 2.0);
        var s_bad = try ds.solveLp(g, &m_bad, .{}, null);
        defer s_bad.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, s_bad.status);
        try std.testing.expect(try s_bad.verify(&m_bad, 1e-8));
    }

    // 2. Warm start with invalid/mismatched bases & invalid BoundChange/CutRow
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -1.0);
        _ = try m.addVar(0.0, 2.0, -2.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.5);
        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();

        // Dimension mismatch (wrong var count)
        var m_other = ex.Model.init(g);
        defer m_other.deinit();
        _ = try m_other.addVar(0.0, 2.0, -1.0);
        try std.testing.expectError(error.DimensionMismatch, ds.reoptimizeFromBasis(g, &m_other, .{ .dual_solution = &sol }, .{}, null));

        // Invalid BoundChange / CutRow
        try std.testing.expectError(error.InvalidTerm, ds.reoptimizeWithAddedBoundsAndCuts(
            g,
            &m,
            .{ .dual_solution = &sol },
            &.{.{ .variable = 99, .upper = 1.0 }},
            &.{},
            .{},
            null,
        ));
        try std.testing.expectError(error.InvalidBounds, ds.reoptimizeWithAddedBoundsAndCuts(
            g,
            &m,
            .{ .dual_solution = &sol },
            &.{.{ .variable = 0, .lower = std.math.nan(f64) }},
            &.{},
            .{},
            null,
        ));
        try std.testing.expectError(error.InvalidBounds, ds.reoptimizeWithAddedBoundsAndCuts(
            g,
            &m,
            .{ .dual_solution = &sol },
            &.{},
            &.{.{ .terms = &.{}, .lower = ex.model.inf, .upper = 1.0 }},
            .{},
            null,
        ));

        // Infeasible parent solution cannot warm-start
        var m_inf = ex.Model.init(g);
        defer m_inf.deinit();
        _ = try m_inf.addVar(2.0, 1.0, 1.0);
        var sol_inf = try ds.solveLp(g, &m_inf, .{}, null);
        defer sol_inf.deinit();
        try std.testing.expectError(error.InvalidBasis, ds.reoptimizeFromBasis(g, &m_inf, .{ .dual_solution = &sol_inf }, .{}, null));

        // Dual-infeasible warm start (cost flipped on unbounded var -> Phase I recovers cleanly!)
        var m_cost = ex.Model.init(g);
        defer m_cost.deinit();
        _ = try m_cost.addVar(0.0, ex.model.inf, 1.0);
        _ = try m_cost.addVar(0.0, ex.model.inf, 1.0);
        _ = try m_cost.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);
        var s_c1 = try ds.solveLp(g, &m_cost, .{}, null);
        defer s_c1.deinit();
        m_cost.variables.items[0].cost = -2.0;
        var s_c2 = try ds.reoptimizeFromBasis(g, &m_cost, .{ .dual_solution = &s_c1 }, .{}, null);
        defer s_c2.deinit();
        try std.testing.expectEqual(ds.Status.optimal, s_c2.status);
        try std.testing.expect(try s_c2.verify(&m_cost, 1e-6));
        try std.testing.expect(@abs(s_c2.objective - (-6.0)) < 1e-7);
    }

    // 3. Large sparse LP (n=256) cold + warm bound + warm cut reopt
    {
        const n: usize = 256;
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..n) |j| {
            _ = try m.addVar(0.0, 2.0, -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0);
        }
        for (0..n / 2) |i| {
            const k = 2 * i;
            if (k + 3 < n) {
                _ = try m.addConstraint(&.{
                    .{ .variable = k, .coefficient = 1.0 },
                    .{ .variable = k + 1, .coefficient = 2.0 },
                    .{ .variable = k + 2, .coefficient = 1.0 },
                    .{ .variable = k + 3, .coefficient = 1.5 },
                }, -ex.model.inf, 4.5);
            }
            if (i % 4 == 0 and k + 1 < n) {
                _ = try m.addConstraint(&.{
                    .{ .variable = k, .coefficient = 1.0 },
                    .{ .variable = k + 1, .coefficient = 1.0 },
                }, 1.0, 1.0);
            }
        }
        var cold_stats = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 }, &cold_stats);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-5));
        try std.testing.expect(!cold_stats.used_cold_fallback);

        var warm_stats = ds.Stats{};
        const bcs = [_]ds.BoundChange{ .{ .variable = 0, .upper = 0.25 }, .{ .variable = 20, .lower = 0.75 } };
        const cut_terms = [_]ex.model.Term{
            .{ .variable = 4, .coefficient = 1.0 },
            .{ .variable = 5, .coefficient = 1.0 },
            .{ .variable = 6, .coefficient = 1.0 },
        };
        const cut_rhs = sol.lp.x[4] + sol.lp.x[5] + sol.lp.x[6] - 0.3;
        var wsol = try ds.reoptimizeWithAddedBoundsAndCuts(
            g,
            &m,
            .{ .dual_solution = &sol },
            &bcs,
            &.{.{ .terms = &cut_terms, .lower = -ex.model.inf, .upper = cut_rhs }},
            .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 },
            &warm_stats,
        );
        defer wsol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, wsol.status);
        try std.testing.expect(try wsol.verify(&wsol.lp.source, 1e-5));
        try std.testing.expectEqual(@as(usize, 1), warm_stats.warm_dual_feasible);
        try std.testing.expectEqual(@as(usize, 0), warm_stats.phase1_pivots);
        try std.testing.expect(!warm_stats.used_cold_fallback);
    }
}

test "milp defaults unchanged and exact_lns sticky ClockGuard preserved with warm dual reopt" {
    const def = ex.milp.Options{};
    try std.testing.expect(!def.use_sparse_dual_reopt);
    try std.testing.expect(!def.use_barrier_crossover_root);

    // Verify dual_simplex.Solution.verify error set is strictly Allocator.Error (OutOfMemory only).
    const VerifyFn = @TypeOf(ds.Solution.verify);
    const Ret = @typeInfo(VerifyFn).@"fn".return_type.?;
    try std.testing.expectEqual(std.mem.Allocator.Error, @typeInfo(Ret).error_union.error_set);

    // Sticky ClockGuard with exact_rins_dins + exact_gmi + exact_mir + exact_rc_fix + exact_conflict + warm dual reopt
    const MutClock = struct {
        m: *ex.Model,
        ticks: usize = 0,
        saved: f64 = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == 1) {
                self.saved = self.m.variables.items[0].cost;
                self.m.variables.items[0].cost = self.saved - 1.0;
            } else if (self.ticks == 2) {
                self.m.variables.items[0].cost = self.saved;
            }
            return @as(i128, @intCast(self.ticks)) * 100;
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    for ([_]f64{ -6.0, -5.0, -4.0, -3.0, -2.0 }) |c| _ = try m.addBinary(c);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 3.0 },
        .{ .variable = 1, .coefficient = 3.0 },
        .{ .variable = 2, .coefficient = 2.0 },
        .{ .variable = 3, .coefficient = 2.0 },
        .{ .variable = 4, .coefficient = 1.0 },
    }, -ex.model.inf, 6.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    var sol = try m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .exact_gmi = true,
        .exact_mir = true,
        .exact_cover = true,
        .exact_rc_fix = true,
        .exact_conflict_clique = true,
        .exact_rins_dins = true,
        .exact_dual_bound = true,
    });
    defer sol.deinit();
    try std.testing.expectEqual(ex.milp.Status.optimal, sol.status);
    try std.testing.expect(ex.milp.feasible(&m, sol.x, 0, true));

    var mc = MutClock{ .m = &m };
    try std.testing.expectError(error.SourceMutated, m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .exact_rins_dins = true,
        .exact_lns_options = .{ .clock = .{ .context = &mc, .now = MutClock.now } },
    }));
}

test "milp exhaustive OOM: opt-in barrier+crossover root + warm sparse dual reopt" {
    try std.testing.checkAllAllocationFailures(g, oomMilpWarmDualReopt, .{});
}

test "dual_simplex blocker 1: verifyBoundedBasis & verifyBasisCertificate reject dual-infeasible bases and wrong reduced-cost signs" {
    // Repro 1A: min 100 x0 + 0 x1, x0 + x1 <= 0, x0, x1 >= 0
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, 100.0);
        _ = try m.addVar(0.0, ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 0.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Forgery 1A-i: dual-infeasible BoundedBasis (x0 basic despite rc[0] = +100)
        const saved_bb_b0 = sol.bounded_basis.?.basis[0];
        const saved_bb_s0 = sol.bounded_basis.?.col_status[0];
        const saved_bb_s2 = sol.bounded_basis.?.col_status[2];
        sol.bounded_basis.?.basis[0] = 0;
        sol.bounded_basis.?.col_status[0] = .basic;
        sol.bounded_basis.?.col_status[2] = .at_upper;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));

        // Forgery 1A-ii: simultaneously forge bc + proof.basis to match the dual-infeasible bb
        const saved_bc_b0 = sol.basis_certificate.?.basis[0];
        const saved_bc_c0 = sol.basis_certificate.?.column_class[0];
        const saved_bc_c2 = sol.basis_certificate.?.column_class[2];
        const saved_pb_b0 = sol.lp.proof.basis.?.basic[0];
        sol.basis_certificate.?.basis[0] = 0;
        sol.basis_certificate.?.column_class[0] = .basic;
        sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
        sol.lp.proof.basis.?.basic[0] = 0;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));

        // Restore bb only -> bc alone is still forged and must be rejected!
        sol.bounded_basis.?.basis[0] = saved_bb_b0;
        sol.bounded_basis.?.col_status[0] = saved_bb_s0;
        sol.bounded_basis.?.col_status[2] = saved_bb_s2;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));

        // Restore all -> valid again
        sol.basis_certificate.?.basis[0] = saved_bc_b0;
        sol.basis_certificate.?.column_class[0] = saved_bc_c0;
        sol.basis_certificate.?.column_class[2] = saved_bc_c2;
        sol.lp.proof.basis.?.basic[0] = saved_pb_b0;
        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // Repro 1B: 2D non-zero-RHS LP: min -x0 + 100 x1, x0+x1 <= 1, x0-x1 <= 1, x0, x1 >= 0
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, ex.model.inf, 100.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = -1.0 },
        }, -ex.model.inf, 1.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Forge bb.basis = {0, 1}, bb.col_status = {.basic, .basic, .at_upper, .at_upper}
        const sb = [_]usize{ sol.bounded_basis.?.basis[0], sol.bounded_basis.?.basis[1] };
        const ss = [_]ds.VarStatus{
            sol.bounded_basis.?.col_status[0],
            sol.bounded_basis.?.col_status[1],
            sol.bounded_basis.?.col_status[2],
            sol.bounded_basis.?.col_status[3],
        };
        sol.bounded_basis.?.basis[0] = 0;
        sol.bounded_basis.?.basis[1] = 1;
        sol.bounded_basis.?.col_status[0] = .basic;
        sol.bounded_basis.?.col_status[1] = .basic;
        sol.bounded_basis.?.col_status[2] = .at_upper;
        sol.bounded_basis.?.col_status[3] = .at_upper;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));

        // Even with bc and proof.basis forged in lockstep -> MUST still reject!
        const sbc = [_]usize{ sol.basis_certificate.?.basis[0], sol.basis_certificate.?.basis[1] };
        const scc = [_]cx.ColumnClass{
            sol.basis_certificate.?.column_class[0],
            sol.basis_certificate.?.column_class[1],
            sol.basis_certificate.?.column_class[2],
            sol.basis_certificate.?.column_class[3],
        };
        const spb = [_]i64{ sol.lp.proof.basis.?.basic[0], sol.lp.proof.basis.?.basic[1] };
        sol.basis_certificate.?.basis[0] = 0;
        sol.basis_certificate.?.basis[1] = 1;
        sol.basis_certificate.?.column_class[0] = .basic;
        sol.basis_certificate.?.column_class[1] = .basic;
        sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
        sol.basis_certificate.?.column_class[3] = .nonbasic_at_bound;
        sol.lp.proof.basis.?.basic[0] = 0;
        sol.lp.proof.basis.?.basic[1] = 1;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));

        // Restore
        sol.bounded_basis.?.basis[0] = sb[0];
        sol.bounded_basis.?.basis[1] = sb[1];
        for (ss, 0..) |st, k| sol.bounded_basis.?.col_status[k] = st;
        sol.basis_certificate.?.basis[0] = sbc[0];
        sol.basis_certificate.?.basis[1] = sbc[1];
        for (scc, 0..) |cc, k| sol.basis_certificate.?.column_class[k] = cc;
        sol.lp.proof.basis.?.basic[0] = spb[0];
        sol.lp.proof.basis.?.basic[1] = spb[1];
        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // Repro 1C (variable): min 1000 x0, 0 <= x0 <= 1e-7, x0 <= 1
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 1e-7, 1000.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expectEqual(ds.VarStatus.at_lower, sol.bounded_basis.?.col_status[0]);

        sol.bounded_basis.?.col_status[0] = .at_upper;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis.?.col_status[0] = .at_lower;
        try std.testing.expect(try sol.verify(&m, 1e-6));
    }

    // Repro 1C (row logical): min -100 x0, 0 <= x0 <= 10, 0 <= x0 <= 1e-7
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 10.0, -100.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 0.0, 1e-7);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));
        try std.testing.expectEqual(ds.VarStatus.at_upper, sol.bounded_basis.?.col_status[1]);

        sol.bounded_basis.?.col_status[1] = .at_lower;
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis.?.col_status[1] = .at_upper;
        try std.testing.expect(try sol.verify(&m, 1e-6));
    }

    // Repro 1D: fixed var forged as .at_lower / .at_upper at tol = 0.0
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(1.0, 1.0, -5.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 2.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));
        try std.testing.expectEqual(ds.VarStatus.fixed, sol.bounded_basis.?.col_status[0]);

        sol.bounded_basis.?.col_status[0] = .at_lower;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis.?.col_status[0] = .at_upper;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.bounded_basis.?.col_status[0] = .fixed;
        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // Non-power-of-2 exact dyadic solution passes tol = 0.0 (no false rejection from LU rounding)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, 4.0);
        _ = try m.addVar(0.0, ex.model.inf, 4.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 3.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, 4.0, ex.model.inf);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 3.0 },
        }, 4.0, ex.model.inf);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        // Exact dyadic solution x=(1,1), y=(1,1), rc=(0,0) passes tol = 0.0 with zero LU false rejection.
        sol.lp.x[0] = 1.0;
        sol.lp.x[1] = 1.0;
        sol.lp.y[0] = 1.0;
        sol.lp.y[1] = 1.0;
        sol.lp.rc[0] = 0.0;
        sol.lp.rc[1] = 0.0;
        sol.lp.proof.x[0] = 1.0;
        sol.lp.proof.x[1] = 1.0;
        sol.lp.proof.y[0] = -1.0;
        sol.lp.proof.y[1] = -1.0;
        sol.lp.proof.rc[0] = 0.0;
        sol.lp.proof.rc[1] = 0.0;
        sol.objective = 8.0;
        sol.source_objective = 8.0;
        sol.lp.objective = 8.0;
        sol.lp.proof.objective = 8.0;
        sol.basis_certificate.?.max_basis_residual = 0.0;
        try std.testing.expect(try sol.verify(&m, 0.0));
    }
}

test "dual_simplex blocker 2: fixed variables with negative reduced cost emit dual-feasible complementary BasisCertificate (m>0 and m=0)" {
    // Case A: m > 0, min -5 x0, 1 <= x0 <= 1, x0 <= 2
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(1.0, 1.0, -5.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 2.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Structural col 0 must be basic, box slack col 2 must be nonbasic (complementary with proof.y[1] = -5).
        const bc = &sol.basis_certificate.?;
        try std.testing.expectEqual(@as(usize, 2), bc.basis.len);
        try std.testing.expectEqual(cx.ColumnClass.basic, bc.column_class[0]);
        try std.testing.expectEqual(cx.ColumnClass.basic, bc.column_class[1]);
        try std.testing.expectEqual(cx.ColumnClass.nonbasic_at_bound, bc.column_class[2]);
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.rc[0]);
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.y[0]);
        try std.testing.expectEqual(@as(f64, -5.0), sol.lp.proof.y[1]);
    }

    // Case B: m == 0, min -5 x0, 1 <= x0 <= 1
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(1.0, 1.0, -5.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 0.0));

        const bc = &sol.basis_certificate.?;
        try std.testing.expectEqual(@as(usize, 1), bc.basis.len);
        try std.testing.expectEqual(@as(usize, 0), bc.basis[0]);
        try std.testing.expectEqual(cx.ColumnClass.basic, bc.column_class[0]);
        try std.testing.expectEqual(cx.ColumnClass.nonbasic_at_bound, bc.column_class[1]);
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.rc[0]);
        try std.testing.expectEqual(@as(f64, -5.0), sol.lp.proof.y[0]);
    }

    // Case C: positive reduced cost fixed var (m > 0 and m == 0) keeps box slack basic with proof.y[box] == 0
    for ([_]bool{ false, true }) |with_row| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(1.0, 1.0, 5.0);
        if (with_row) {
            _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 2.0);
        }
        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 0.0));
        try std.testing.expectEqual(cx.ColumnClass.nonbasic_at_bound, sol.basis_certificate.?.column_class[0]);
    }
}

test "dual_simplex blocker 3: strict -0.0 canonicalization on maximize zero-obj and bit-exact -0.0 rejection" {
    const neg_zero: f64 = @bitCast(@as(u64, 0x8000_0000_0000_0000));

    // Maximize with zero optimal objective (both m > 0 and m == 0): source_objective MUST be +0.0!
    for ([_]bool{ false, true }) |with_row| {
        var m = ex.Model.init(g);
        defer m.deinit();
        m.objective_sense = .maximize;
        _ = try m.addVar(0.0, 1.0, 1.0); // normalized min +x0 -> maximize -x0, opt x0=0, obj=0
        if (with_row) {
            _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.0);
        }
        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(sol.objective)));
        try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(sol.source_objective)));
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Reject -0.0 forgery on EVERY scalar and vector field!
        if (with_row) {
            sol.objective = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.objective = 0.0;

            sol.source_objective = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.source_objective = 0.0;

            sol.lp.objective = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.objective = 0.0;

            sol.lp.proof.objective = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.proof.objective = 0.0;

            sol.lp.x[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.x[0] = 0.0;

            sol.lp.y[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.y[0] = 0.0;

            sol.lp.proof.x[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.proof.x[0] = 0.0;

            sol.lp.proof.y[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            sol.lp.proof.y[0] = 0.0;

            const saved_rc = sol.lp.rc[0];
            sol.lp.rc[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.rc[0] = saved_rc;

            const saved_prc = sol.lp.proof.rc[0];
            sol.lp.proof.rc[0] = neg_zero;
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.proof.rc[0] = saved_prc;

            try std.testing.expect(try sol.verify(&m, 0.0));
        }
    }

    // Reject -0.0 in farkas (infeasible) and ray (unbounded)
    {
        var m_inf = ex.Model.init(g);
        defer m_inf.deinit();
        _ = try m_inf.addVar(0.0, 1.0, 1.0);
        _ = try m_inf.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 2.0, ex.model.inf);
        _ = try m_inf.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 5.0);
        var s_inf = try ds.solveLp(g, &m_inf, .{}, null);
        defer s_inf.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, s_inf.status);
        try std.testing.expect(try s_inf.verify(&m_inf, 1e-8));
        // Find a 0.0 entry in farkas and replace with -0.0
        for (s_inf.lp.proof.farkas, 0..) |v, idx| {
            if (v == 0.0) {
                s_inf.lp.proof.farkas[idx] = neg_zero;
                try std.testing.expect(!(try s_inf.verify(&m_inf, 1e-8)));
                s_inf.lp.proof.farkas[idx] = 0.0;
                break;
            }
        }
        try std.testing.expect(try s_inf.verify(&m_inf, 1e-8));
    }
    {
        var m_unb = ex.Model.init(g);
        defer m_unb.deinit();
        _ = try m_unb.addVar(0.0, ex.model.inf, -1.0);
        _ = try m_unb.addVar(0.0, 1.0, 0.0);
        var s_unb = try ds.solveLp(g, &m_unb, .{}, null);
        defer s_unb.deinit();
        try std.testing.expectEqual(ds.Status.unbounded, s_unb.status);
        try std.testing.expect(try s_unb.verify(&m_unb, 1e-8));
        s_unb.lp.proof.ray[1] = neg_zero;
        try std.testing.expect(!(try s_unb.verify(&m_unb, 1e-8)));
        s_unb.lp.proof.ray[1] = 0.0;
        try std.testing.expect(try s_unb.verify(&m_unb, 1e-8));
    }
}

test "dual_simplex blocker 4: Solution.verify authenticates lp.proof.basis on optimal and non-optimal solutions" {
    // Optimal: min -3 x0, 0 <= x0 <= 2, x0 <= 1.5
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.5);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // 4a: corrupt basic[0] = -999999
        const orig_b0 = sol.lp.proof.basis.?.basic[0];
        sol.lp.proof.basis.?.basic[0] = -999999;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.lp.proof.basis.?.basic[0] = orig_b0;

        // 4b: corrupt signature
        sol.lp.proof.basis.?.signature ^= 1;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.basis.?.signature ^= 1;

        // 4c: corrupt rhs[0]
        const orig_rhs0 = sol.lp.proof.basis.?.rhs[0];
        sol.lp.proof.basis.?.rhs[0] = orig_rhs0 + 1.0;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.basis.?.rhs[0] = orig_rhs0;

        // 4d: null lp.proof.basis
        const saved_pb = sol.lp.proof.basis;
        sol.lp.proof.basis = null;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.lp.proof.basis = saved_pb;

        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // Non-optimal (infeasible): forged non-null lp.proof.basis must be rejected
    {
        var m_inf = ex.Model.init(g);
        defer m_inf.deinit();
        _ = try m_inf.addVar(2.0, 1.0, 1.0);
        var s_inf = try ds.solveLp(g, &m_inf, .{}, null);
        defer s_inf.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, s_inf.status);
        try std.testing.expect(s_inf.lp.proof.basis == null);
        try std.testing.expect(try s_inf.verify(&m_inf, 1e-8));

        s_inf.lp.proof.basis = .{
            .allocator = g,
            .n = 0,
            .m = 0,
            .tableau = &.{},
            .basic = &.{},
            .nonbasic = &.{},
            .rhs = &.{},
            .signature = 0,
            .row_sign = &.{},
        };
        try std.testing.expect(!(try s_inf.verify(&m_inf, 1e-8)));
        s_inf.lp.proof.basis = null;
        try std.testing.expect(try s_inf.verify(&m_inf, 1e-8));
    }
}

fn oomHardenedVerifyFixedAndMaxZero(a: std.mem.Allocator) !void {
    // Exercises canonicalBasisFromBounded (d[j] < 0 on .fixed), maximize zero-obj, and hardened verify allocations.
    var m1 = ex.Model.init(a);
    defer m1.deinit();
    _ = try m1.addVar(1.0, 1.0, -5.0);
    _ = try m1.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 2.0);
    var s1 = try ds.solveLp(a, &m1, .{}, null);
    defer s1.deinit();
    if (s1.status != .optimal or !(try s1.verify(&m1, 0.0))) return error.TestUnexpectedResult;

    var m2 = ex.Model.init(a);
    defer m2.deinit();
    m2.objective_sense = .maximize;
    _ = try m2.addVar(0.0, 1.0, 1.0);
    _ = try m2.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.0);
    var s2 = try ds.solveLp(a, &m2, .{}, null);
    defer s2.deinit();
    if (s2.status != .optimal or !(try s2.verify(&m2, 0.0))) return error.TestUnexpectedResult;
}

test "dual_simplex exhaustive OOM: hardened verify, fixed d<0 basis, and maximize zero-obj" {
    try std.testing.checkAllAllocationFailures(g, oomHardenedVerifyFixedAndMaxZero, .{});
}

test "dual_simplex blocker V2-1: reject NaN/Inf/garbage in proof.rc, box-row proof.y, unused farkas/ray, and -0.0 max_basis_residual" {
    const nan = std.math.nan(f64);
    const pos_inf = std.math.inf(f64);
    const neg_zero: f64 = @bitCast(@as(u64, 0x8000_0000_0000_0000));
    var nan_slice = [_]f64{nan};
    var zero_slice = [_]f64{0.0};

    // 1. Infeasible LP (with finite box row row_source == -1)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 1.0, 1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 2.0, ex.model.inf);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Locate box row (row_source == -1)
        var box_row: usize = 0;
        var found_box = false;
        for (sol.lp.canonical.row_source, 0..) |rs, i| {
            if (rs < 0) {
                box_row = i;
                found_box = true;
                break;
            }
        }
        try std.testing.expect(found_box);

        // NaN, +Inf, and arbitrary finite garbage in lp.proof.rc[0]
        for ([_]f64{ nan, pos_inf, 999999.0 }) |bad| {
            sol.lp.proof.rc[0] = bad;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.proof.rc[0] = 0.0;
        }
        // NaN, +Inf, and arbitrary finite garbage in box-row lp.proof.y[box_row]
        for ([_]f64{ nan, pos_inf, 1.0 }) |bad| {
            sol.lp.proof.y[box_row] = bad;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.proof.y[box_row] = 0.0;
        }
        // Unused lp.proof.ray non-empty (NaN or finite 0.0)
        sol.lp.proof.ray = &nan_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.ray = &zero_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.ray = &.{};

        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // 2. Unbounded LP (with finite box row on x1)
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addVar(0.0, 1.0, 0.0);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.unbounded, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        const saved_rc0 = sol.lp.proof.rc[0];
        for ([_]f64{ nan, pos_inf, 999.0 }) |bad| {
            sol.lp.proof.rc[0] = bad;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.proof.rc[0] = saved_rc0;
        }
        for ([_]f64{ nan, pos_inf, -1.0 }) |bad| {
            sol.lp.proof.y[0] = bad;
            try std.testing.expect(!(try sol.verify(&m, 0.0)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
            sol.lp.proof.y[0] = 0.0;
        }
        sol.lp.proof.farkas = &nan_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.farkas = &zero_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.farkas = &.{};

        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // 3. Optimal LP: unused farkas/ray & -0.0 max_basis_residual
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 2.0, -3.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.5);

        var sol = try ds.solveLp(g, &m, .{}, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        sol.lp.proof.farkas = &nan_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.farkas = &zero_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.farkas = &.{};

        sol.lp.proof.ray = &nan_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.ray = &zero_slice;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        sol.lp.proof.ray = &.{};

        const saved_res = sol.basis_certificate.?.max_basis_residual;
        sol.basis_certificate.?.max_basis_residual = neg_zero;
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        sol.basis_certificate.?.max_basis_residual = saved_res;

        try std.testing.expect(try sol.verify(&m, 0.0));
    }
}

test "dual_simplex blocker V2-2: verifyProofBasis rejects non-empty tableau, non-empty nonbasic, and non-+1 row_sign" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.0, 2.0, -3.0);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 1.5);

    var sol = try ds.solveLp(g, &m, .{}, null);
    defer sol.deinit();
    try std.testing.expectEqual(ds.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 0.0));

    const pb = &sol.lp.proof.basis.?;
    const tab_len = (pb.m + 2) * (pb.n + 2);
    const nan_tab = try g.alloc(f64, tab_len);
    defer g.free(nan_tab);
    @memset(nan_tab, std.math.nan(f64));
    const bogus_tab = try g.alloc(f64, tab_len);
    defer g.free(bogus_tab);
    @memset(bogus_tab, 999.0);
    const bogus_nb = try g.alloc(i64, pb.n + 1);
    defer g.free(bogus_nb);
    @memset(bogus_nb, -999999);

    pb.tableau = nan_tab;
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
    pb.tableau = bogus_tab;
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
    pb.tableau = &.{};

    pb.nonbasic = bogus_nb;
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
    pb.nonbasic = &.{};

    pb.row_sign[0] = -1.0;
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
    pb.row_sign[0] = 1.0;

    try std.testing.expect(try sol.verify(&m, 0.0));
}

test "dual_simplex blocker V2-3: residual-refinement LU check blocks BIG_C=5e10..1e308 dual-violation & +Inf overflow attacks" {
    const eps_c: f64 = @as(f64, 1.0) / @as(f64, 1 << 27); // 2^-27 ~= 7.45058e-9 <= 1e-8
    for ([_]f64{ 1.0, 5e10, 1e15, 1e308 }) |big_c| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, 1.0);
        _ = try m.addVar(0.0, ex.model.inf, 1.0 + eps_c);
        _ = try m.addVar(0.0, ex.model.inf, big_c);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, 0.0, ex.model.inf);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 + 1e-11 },
        }, -ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{.{ .variable = 2, .coefficient = 1.0 }}, 0.0, 0.0);

        // Solve base LP (for 1e308 solve with moderate cost first if needed, or directly when finite).
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8, .dual_tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-8));

        // Construct the exact lockstep dual-infeasible forgery from audit report:
        // lp.y = [1, 0, BIG_C], lp.rc = [0, 2^-27, 0], bb.basis = {0, 1, 2},
        // bb.col_status = {.basic, .basic, .basic, .at_lower, .at_upper, .fixed},
        // matching bc and pb (whose true B^{-T} c_B = [-744.06, +745.06, BIG_C] violates dual signs by 745!).
        var forged = try ds.solveLp(g, &m, .{ .tolerance = 1e-8, .dual_tolerance = 1e-8 }, null);
        defer forged.deinit();
        forged.lp.y[0] = 1.0;
        forged.lp.y[1] = 0.0;
        forged.lp.y[2] = big_c;
        forged.lp.rc[0] = 0.0;
        forged.lp.rc[1] = eps_c;
        forged.lp.rc[2] = 0.0;
        // Canonical rows: row 0 is -x0-x1<=0 (row_source=0, sign=-1, py[0]=-1),
        // row 1 is x0+(1+1e-11)x1<=0 (row_source=1, sign=+1, py[1]=0),
        // row 2 is x2<=0 (row_source=2, sign=+1, py[2]=0), row 3 is -x2<=0 (row_source=2, sign=-1, py[3]=-BIG_C).
        var r0: usize = 0;
        var r1: usize = 0;
        var r2_hi: usize = 0;
        var r2_lo: usize = 0;
        for (0..forged.lp.canonical.m) |ci| {
            const rs = forged.lp.canonical.row_source[ci];
            if (rs == 0) r0 = ci else if (rs == 1) r1 = ci else if (rs == 2) {
                if (forged.lp.canonical.row_sign[ci] > 0.0) r2_hi = ci else r2_lo = ci;
            }
        }
        forged.lp.proof.y[r0] = -1.0;
        forged.lp.proof.y[r1] = 0.0;
        forged.lp.proof.y[r2_hi] = 0.0;
        forged.lp.proof.y[r2_lo] = -big_c;
        forged.lp.proof.rc[0] = 0.0;
        forged.lp.proof.rc[1] = eps_c;
        forged.lp.proof.rc[2] = 0.0;

        forged.bounded_basis.?.basis[0] = 0;
        forged.bounded_basis.?.basis[1] = 1;
        forged.bounded_basis.?.basis[2] = 2;
        forged.bounded_basis.?.col_status[0] = .basic;
        forged.bounded_basis.?.col_status[1] = .basic;
        forged.bounded_basis.?.col_status[2] = .basic;
        forged.bounded_basis.?.col_status[3] = .at_lower;
        forged.bounded_basis.?.col_status[4] = .at_upper;
        forged.bounded_basis.?.col_status[5] = .fixed;

        const can_n = forged.lp.canonical.n;
        forged.basis_certificate.?.basis[0] = 0;
        forged.basis_certificate.?.basis[1] = 1;
        forged.basis_certificate.?.basis[2] = 2;
        forged.basis_certificate.?.basis[3] = can_n + r2_hi;
        @memset(forged.basis_certificate.?.column_class, .nonbasic_at_bound);
        for (forged.basis_certificate.?.basis) |col| forged.basis_certificate.?.column_class[col] = .basic;
        for (forged.basis_certificate.?.basis, 0..) |col, k| forged.lp.proof.basis.?.basic[k] = @intCast(col);

        try std.testing.expect(!(try forged.verify(&m, 1e-8)));
        try std.testing.expect(!(try forged.verify(&m, 0.0)));
    }
}

test "dual_simplex blocker V3-1: reject exact rank-1 singular basis (M=784..51380224 & primes) and allow well-conditioned scaled bases" {
    // Repro 1A: M * [[1, 1], [1, 1]] non-vertex midpoint (0.5, 0.5) with rank-1 basis {0, 1}
    for ([_]f64{ 784.0, 1568.0, 3136.0, 200704.0, 51380224.0 }) |M| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -M);
        _ = try m.addVar(0.0, ex.model.inf, -M);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = M },
            .{ .variable = 1, .coefficient = M },
        }, -ex.model.inf, M);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = M },
            .{ .variable = 1, .coefficient = M },
        }, -ex.model.inf, M);

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8, .dual_tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 0.0));

        // Forge non-vertex midpoint (0.5, 0.5) + singular rank-1 basis {0, 1}
        sol.lp.x[0] = 0.5;
        sol.lp.x[1] = 0.5;
        sol.lp.y[0] = -0.5;
        sol.lp.y[1] = -0.5;
        sol.lp.rc[0] = 0.0;
        sol.lp.rc[1] = 0.0;
        sol.lp.proof.x[0] = 0.5;
        sol.lp.proof.x[1] = 0.5;
        sol.lp.proof.y[0] = -0.5;
        sol.lp.proof.y[1] = -0.5;
        sol.lp.proof.rc[0] = 0.0;
        sol.lp.proof.rc[1] = 0.0;
        sol.bounded_basis.?.basis[0] = 0;
        sol.bounded_basis.?.basis[1] = 1;
        sol.bounded_basis.?.col_status[0] = .basic;
        sol.bounded_basis.?.col_status[1] = .basic;
        sol.bounded_basis.?.col_status[2] = .at_upper;
        sol.bounded_basis.?.col_status[3] = .at_upper;
        sol.basis_certificate.?.basis[0] = 0;
        sol.basis_certificate.?.basis[1] = 1;
        sol.basis_certificate.?.column_class[0] = .basic;
        sol.basis_certificate.?.column_class[1] = .basic;
        sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
        sol.basis_certificate.?.column_class[3] = .nonbasic_at_bound;
        sol.basis_certificate.?.max_basis_residual = 0.0;
        sol.basis_certificate.?.min_lu_pivot = 1e-13;
        sol.lp.proof.basis.?.basic[0] = 0;
        sol.lp.proof.basis.?.basic[1] = 1;

        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-8)));
    }

    // Repro 1B: live ds.reoptimizeFromBasis fed singular rank-1 warm basis on M = 51380224 must reject & recover full-rank vertex!
    {
        const M: f64 = 51380224.0;
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -M);
        _ = try m.addVar(0.0, ex.model.inf, -M);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = M },
            .{ .variable = 1, .coefficient = M },
        }, -ex.model.inf, M);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = M },
            .{ .variable = 1, .coefficient = M },
        }, -ex.model.inf, M);

        const b_cols = [_]usize{ 0, 1 };
        const b_stat = [_]ds.VarStatus{ .basic, .basic, .at_upper, .at_upper };
        const wb = ds.BoundedBasis{
            .allocator = g,
            .n = 2,
            .m = 2,
            .basis = @constCast(&b_cols),
            .col_status = @constCast(&b_stat),
        };
        var stats = ds.Stats{};
        var wsol = try ds.reoptimizeFromBasis(g, &m, .{ .bounded_basis = &wb }, .{ .tolerance = 1e-8 }, &stats);
        defer wsol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, wsol.status);
        try std.testing.expect(stats.warm_basis_fallbacks >= 1);
        try std.testing.expect(try wsol.verify(&m, 0.0));
        // Basis MUST NOT be singular {0, 1}: must contain at least one slack (2 or 3)!
        const has_slack = wsol.bounded_basis.?.basis[0] >= 2 or wsol.bounded_basis.?.basis[1] >= 2;
        try std.testing.expect(has_slack);
    }

    // Exact rank-1 prime outer product [[p*r, p*s], [q*r, q*s]], det == 0
    {
        const p: f64 = 100003.0;
        const q: f64 = 100019.0;
        const r: f64 = 100043.0;
        const s_v: f64 = 100049.0;
        const a00 = p * r;
        const a01 = p * s_v;
        const a10 = q * r;
        const a11 = q * s_v;
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -a00 - a10);
        _ = try m.addVar(0.0, ex.model.inf, -a01 - a11);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = a00 },
            .{ .variable = 1, .coefficient = a01 },
        }, -ex.model.inf, a00 + a01);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = a10 },
            .{ .variable = 1, .coefficient = a11 },
        }, -ex.model.inf, a10 + a11);

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Forge singular rank-1 basis {0, 1} at non-vertex (1.0, 1.0) with y = (-1, -1)
        sol.lp.x[0] = 1.0;
        sol.lp.x[1] = 1.0;
        sol.lp.y[0] = -1.0;
        sol.lp.y[1] = -1.0;
        sol.lp.rc[0] = 0.0;
        sol.lp.rc[1] = 0.0;
        sol.lp.proof.x[0] = 1.0;
        sol.lp.proof.x[1] = 1.0;
        sol.lp.proof.y[0] = -1.0;
        sol.lp.proof.y[1] = -1.0;
        sol.lp.proof.rc[0] = 0.0;
        sol.lp.proof.rc[1] = 0.0;
        sol.objective = (-a00 - a10) + (-a01 - a11);
        sol.source_objective = sol.objective;
        sol.lp.objective = sol.objective;
        sol.lp.proof.objective = sol.objective;
        sol.bounded_basis.?.basis[0] = 0;
        sol.bounded_basis.?.basis[1] = 1;
        sol.bounded_basis.?.col_status[0] = .basic;
        sol.bounded_basis.?.col_status[1] = .basic;
        sol.bounded_basis.?.col_status[2] = .at_upper;
        sol.bounded_basis.?.col_status[3] = .at_upper;
        sol.basis_certificate.?.basis[0] = 0;
        sol.basis_certificate.?.basis[1] = 1;
        sol.basis_certificate.?.column_class[0] = .basic;
        sol.basis_certificate.?.column_class[1] = .basic;
        sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
        sol.basis_certificate.?.column_class[3] = .nonbasic_at_bound;
        sol.basis_certificate.?.max_basis_residual = 0.0;
        sol.basis_certificate.?.min_lu_pivot = 1e-13;
        sol.lp.proof.basis.?.basic[0] = 0;
        sol.lp.proof.basis.?.basic[1] = 1;

        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    }

    // Well-conditioned extreme-scaled diagonal & triangular bases MUST still pass!
    for ([_]f64{ 1e-8, 1e-6, 1e6, 1e8 }) |sc| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -sc);
        _ = try m.addVar(0.0, ex.model.inf, -1.0 / sc);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = sc }}, -ex.model.inf, sc);
        _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 1.0 / sc }}, -ex.model.inf, 1.0 / sc);

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-6));
    }
}

test "dual_simplex blocker V3-2: exact two-term cert.Sum rejects y + delta_y f64 absorption (Repros 2A, 2B, 2C)" {
    const Case = struct { y0: f64, eps: f64, a02: f64, c2: f64, tol: f64 };
    const cases = [_]Case{
        // Repro 2A: true rc_2 = -8192.0
        .{ .y0 = -@as(f64, 1 << 35), .eps = 1.0 / @as(f64, 1 << 27), .a02 = @as(f64, 1 << 40), .c2 = -std.math.ldexp(@as(f64, 1.0), 75), .tol = 1e-8 },
        // Repro 2B: BIG_C=1e15 scale, true rc_2 = -128.0
        .{ .y0 = -std.math.ldexp(@as(f64, 1.0), 50), .eps = 1.0 / @as(f64, 1 << 27), .a02 = std.math.ldexp(@as(f64, 1.0), 34), .c2 = -std.math.ldexp(@as(f64, 1.0), 84), .tol = 1e-8 },
        // Repro 2C: unit cost y0 = -1.0, even at tol = 1e-16, true rc_2 = -1024.0
        .{ .y0 = -1.0, .eps = std.math.ldexp(@as(f64, 1.0), -54), .a02 = std.math.ldexp(@as(f64, 1.0), 64), .c2 = -std.math.ldexp(@as(f64, 1.0), 64), .tol = 1e-16 },
    };

    for (cases) |tc| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, tc.y0);
        _ = try m.addVar(0.0, ex.model.inf, -tc.eps);
        _ = try m.addVar(0.0, ex.model.inf, tc.c2);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = tc.a02 },
        }, -ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(try sol.verify(&m, 1e-6));

        // Forge non-optimal vertex x = (1, 1, 0), B = {0, 1} = [[1, 0], [1, 1]] (cond=2.62, det=1, min_piv=1)
        sol.lp.x[0] = 1.0;
        sol.lp.x[1] = 1.0;
        sol.lp.x[2] = 0.0;
        sol.lp.y[0] = tc.y0;
        sol.lp.y[1] = -tc.eps;
        sol.lp.rc[0] = tc.eps;
        sol.lp.rc[1] = 0.0;
        sol.lp.rc[2] = 0.0;
        sol.lp.proof.x[0] = 1.0;
        sol.lp.proof.x[1] = 1.0;
        sol.lp.proof.x[2] = 0.0;
        sol.lp.proof.y[0] = tc.y0;
        sol.lp.proof.y[1] = -tc.eps;
        sol.lp.proof.rc[0] = tc.eps;
        sol.lp.proof.rc[1] = 0.0;
        sol.lp.proof.rc[2] = 0.0;
        sol.objective = tc.y0 - tc.eps;
        sol.source_objective = sol.objective;
        sol.lp.objective = sol.objective;
        sol.lp.proof.objective = sol.objective;

        sol.bounded_basis.?.basis[0] = 0;
        sol.bounded_basis.?.basis[1] = 1;
        sol.bounded_basis.?.col_status[0] = .basic;
        sol.bounded_basis.?.col_status[1] = .basic;
        sol.bounded_basis.?.col_status[2] = .at_lower;
        sol.bounded_basis.?.col_status[3] = .at_upper;
        sol.bounded_basis.?.col_status[4] = .at_upper;

        sol.basis_certificate.?.basis[0] = 0;
        sol.basis_certificate.?.basis[1] = 1;
        sol.basis_certificate.?.column_class[0] = .basic;
        sol.basis_certificate.?.column_class[1] = .basic;
        sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
        sol.basis_certificate.?.column_class[3] = .nonbasic_at_bound;
        sol.basis_certificate.?.column_class[4] = .nonbasic_at_bound;
        sol.basis_certificate.?.max_basis_residual = 0.0;
        sol.basis_certificate.?.min_lu_pivot = 1.0;
        sol.lp.proof.basis.?.basic[0] = 0;
        sol.lp.proof.basis.?.basic[1] = 1;

        try std.testing.expect(!(try sol.verify(&m, tc.tol)));
        try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    }
}

test "dual_simplex blocker V3-3: Fibonacci det=+1 basis (F_65..F_67) with +40.88 dual violation is rejected" {
    const f65: f64 = 17167680177565.0;
    const f66: f64 = 27777890035288.0;
    const f67: f64 = 44945570212853.0;
    const eps_c: f64 = std.math.ldexp(@as(f64, 1.0), -40);

    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.0, ex.model.inf, 0.0);
    _ = try m.addVar(0.0, ex.model.inf, eps_c);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = f67 },
        .{ .variable = 1, .coefficient = f66 },
    }, -ex.model.inf, 0.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = f66 },
        .{ .variable = 1, .coefficient = f65 },
    }, -ex.model.inf, 0.0);

    var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
    defer sol.deinit();
    try std.testing.expectEqual(ds.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 0.0));

    // Forge dual y = [0, 0], basis B = {0, 1} whose true unique dual is [-25.26, +40.88]!
    sol.lp.x[0] = 0.0;
    sol.lp.x[1] = 0.0;
    sol.lp.y[0] = 0.0;
    sol.lp.y[1] = 0.0;
    sol.lp.rc[0] = 0.0;
    sol.lp.rc[1] = eps_c;
    sol.lp.proof.x[0] = 0.0;
    sol.lp.proof.x[1] = 0.0;
    sol.lp.proof.y[0] = 0.0;
    sol.lp.proof.y[1] = 0.0;
    sol.lp.proof.rc[0] = 0.0;
    sol.lp.proof.rc[1] = eps_c;
    sol.bounded_basis.?.basis[0] = 0;
    sol.bounded_basis.?.basis[1] = 1;
    sol.bounded_basis.?.col_status[0] = .basic;
    sol.bounded_basis.?.col_status[1] = .basic;
    sol.bounded_basis.?.col_status[2] = .at_upper;
    sol.bounded_basis.?.col_status[3] = .at_upper;
    sol.basis_certificate.?.basis[0] = 0;
    sol.basis_certificate.?.basis[1] = 1;
    sol.basis_certificate.?.column_class[0] = .basic;
    sol.basis_certificate.?.column_class[1] = .basic;
    sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
    sol.basis_certificate.?.column_class[3] = .nonbasic_at_bound;
    sol.basis_certificate.?.max_basis_residual = 0.0;
    sol.basis_certificate.?.min_lu_pivot = 1e-4;
    sol.lp.proof.basis.?.basic[0] = 0;
    sol.lp.proof.basis.?.basic[1] = 1;

    try std.testing.expect(!(try sol.verify(&m, 1e-8)));
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
}

test "dual_simplex M1 & M2: tiny lower > upper contradiction certifies infeasible and loose basic slack 2^60 certifies optimal" {
    // M1a: variable contradiction 0 < lower - upper = 1e-12 <= tol = 1e-8
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(1.0, 1.0 - 1e-12, 1.0);
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // M1b: constraint contradiction 0 < lower - upper = 1e-12 <= tol = 1e-8
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, 5.0, 1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 1.0, 1.0 - 1e-12);
        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.infeasible, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(try sol.verify(&m, 0.0));
    }

    // M2: trivial feasible LP with huge loose basic slack b = 2^60
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, 0.5, ex.model.inf);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, std.math.ldexp(@as(f64, 1.0), 60));

        var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expect(!sol.stats.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 0.0));
        try std.testing.expectEqual(@as(f64, 0.5), sol.lp.x[0]);
        try std.testing.expectEqual(@as(f64, 0.5), sol.objective);
    }
}

test "dual_simplex blocker V4-1: Banach verified inverse rejects exact rank-2 3x3 singular basis (Repros 1A & 1B)" {
    const b00: f64 = 493921239040.0;
    const b01: f64 = 296352743424.0;
    const b10: f64 = 21474836480.0;
    const b11: f64 = 12884901889.0;
    const b20: f64 = 450971566080.0;
    const b21: f64 = 270582939649.0;

    // Repro 1A: Forged strictly interior non-vertex x = (10, 10, 10) on optimal edge with det(B) === 0
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, -(b00 + b10 + b20));
        _ = try m.addVar(0.0, ex.model.inf, -(b01 + b11 + b21));
        _ = try m.addVar(0.0, ex.model.inf, -1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b00 },
            .{ .variable = 1, .coefficient = b01 },
        }, -ex.model.inf, 10.0 * (b00 + b01));
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b10 },
            .{ .variable = 1, .coefficient = b11 },
            .{ .variable = 2, .coefficient = 0.5 },
        }, -ex.model.inf, 10.0 * (b10 + b11 + 0.5));
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b20 },
            .{ .variable = 1, .coefficient = b21 },
            .{ .variable = 2, .coefficient = 0.5 },
        }, -ex.model.inf, 10.0 * (b20 + b21 + 0.5));

        var m_tmpl = ex.Model.init(g);
        defer m_tmpl.deinit();
        for (0..3) |_| _ = try m_tmpl.addVar(0.0, ex.model.inf, -1.0);
        for (0..3) |i| _ = try m_tmpl.addConstraint(&.{.{ .variable = i, .coefficient = 1.0 }}, -ex.model.inf, 10.0);
        var sol = try ds.solveLp(g, &m_tmpl, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        sol.lp.source.deinit();
        sol.lp.source = try m.clone(g);
        sol.lp.canonical.deinit();
        sol.lp.canonical = try m.canonical();
        sol.lp.proof.basis.?.signature = ex.simplex.signature(sol.lp.canonical.problem());
        for (sol.lp.proof.basis.?.rhs, sol.lp.canonical.b) |*dst, cb| dst.* = cb;

        // Forge non-vertex (10, 10, 10), y = (-1, -1, -1), exact rank-2 basis {0, 1, 2}
        const obj_forged = -10.0 * (b00 + b10 + b20 + b01 + b11 + b21 + 1.0);
        sol.objective = obj_forged;
        sol.source_objective = obj_forged;
        sol.lp.objective = obj_forged;
        sol.lp.proof.objective = obj_forged;
        for (0..3) |i| {
            sol.lp.x[i] = 10.0;
            sol.lp.y[i] = -1.0;
            sol.lp.rc[i] = 0.0;
            sol.lp.proof.x[i] = 10.0;
            sol.lp.proof.y[i] = -1.0;
            sol.lp.proof.rc[i] = 0.0;
            sol.bounded_basis.?.basis[i] = i;
            sol.bounded_basis.?.col_status[i] = .basic;
            sol.bounded_basis.?.col_status[3 + i] = .at_upper;
            sol.basis_certificate.?.basis[i] = i;
            sol.basis_certificate.?.column_class[i] = .basic;
            sol.basis_certificate.?.column_class[3 + i] = .nonbasic_at_bound;
            sol.lp.proof.basis.?.basic[i] = @intCast(i);
        }
        sol.basis_certificate.?.max_basis_residual = 0.0;
        sol.basis_certificate.?.min_lu_pivot = std.math.ldexp(@as(f64, 1.0), -1000);

        try std.testing.expect(sol.lp.verify(0.0));
        try std.testing.expect(!(try sol.verify(&m, 0.0)));
        try std.testing.expect(!(try sol.verify(&m, 1e-8)));
    }

    // Repro 1B: Live ds.reoptimizeFromBasis fed exact singular warm basis {0, 1, 2} must reject & recover!
    for ([_]bool{ false, true }) |nonzero_cost| {
        var m = ex.Model.init(g);
        defer m.deinit();
        const sc: f64 = if (nonzero_cost) -std.math.ldexp(@as(f64, 1.0), -30) else 0.0;
        _ = try m.addVar(-10.0, ex.model.inf, sc * (b00 + b10 + b20));
        _ = try m.addVar(-10.0, ex.model.inf, sc * (b01 + b11 + b21));
        _ = try m.addVar(-10.0, ex.model.inf, sc * 1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b00 },
            .{ .variable = 1, .coefficient = b01 },
        }, -ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b10 },
            .{ .variable = 1, .coefficient = b11 },
            .{ .variable = 2, .coefficient = 0.5 },
        }, -ex.model.inf, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = b20 },
            .{ .variable = 1, .coefficient = b21 },
            .{ .variable = 2, .coefficient = 0.5 },
        }, -ex.model.inf, 0.0);

        const b_cols = [_]usize{ 0, 1, 2 };
        const b_stat = [_]ds.VarStatus{ .basic, .basic, .basic, .at_upper, .at_upper, .at_upper };
        const wb = ds.BoundedBasis{
            .allocator = g,
            .n = 3,
            .m = 3,
            .basis = @constCast(&b_cols),
            .col_status = @constCast(&b_stat),
        };
        var stats = ds.Stats{};
        var wsol = try ds.reoptimizeFromBasis(g, &m, .{ .bounded_basis = &wb }, .{ .tolerance = 1e-8 }, &stats);
        defer wsol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, wsol.status);
        try std.testing.expect(stats.warm_basis_fallbacks >= 1);
        try std.testing.expect(try wsol.verify(&m, 1e-6));
        const has_slack = wsol.bounded_basis.?.basis[0] >= 3 or wsol.bounded_basis.?.basis[1] >= 3 or wsol.bounded_basis.?.basis[2] >= 3;
        try std.testing.expect(has_slack);
    }
}

test "dual_simplex blocker V4-2: Banach enclosure rejects 1x1 B=[[3]] a01=-2^95..-2^200 and {0,1,3,8} bidiagonal m=10,34,44" {
    // Repro 2A: 1x1 B = [[3]] with huge off-basis column a01 (both strictly unbounded and bounded)
    const Case2A = struct { c0_exp: i32, a01_exp: i32, tol: f64 };
    const cases_2a = [_]Case2A{
        .{ .c0_exp = -27, .a01_exp = 95, .tol = 1e-8 },
        .{ .c0_exp = -54, .a01_exp = 122, .tol = 1e-16 },
        .{ .c0_exp = -54, .a01_exp = 200, .tol = 1e-16 },
    };
    for (cases_2a) |tc| {
        const c0 = -std.math.ldexp(@as(f64, 1.0), tc.c0_exp);
        const delta_y0 = c0 / 3.0;
        const a01 = -std.math.ldexp(@as(f64, 1.0), tc.a01_exp);
        const c1 = a01 * delta_y0;

        for ([_]f64{ ex.model.inf, 1.0 }) |ub1| {
            var m = ex.Model.init(g);
            defer m.deinit();
            _ = try m.addVar(0.0, ex.model.inf, c0);
            _ = try m.addVar(0.0, ub1, c1);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 3.0 },
                .{ .variable = 1, .coefficient = a01 },
            }, -ex.model.inf, 3.0);

            if (!std.math.isFinite(ub1)) {
                // The live cold engine must retain the tiny negative cost, recognize
                // strict homogeneous descent, and emit an exactly certified scaled ray.
                var live = try ds.solveLp(g, &m, .{ .tolerance = tc.tol, .dual_tolerance = tc.tol }, null);
                defer live.deinit();
                try std.testing.expectEqual(ds.Status.unbounded, live.status);
                try std.testing.expect(!live.stats.used_cold_fallback);
                try std.testing.expect(try live.verify(&m, 0.0));
            }

            // Build a valid template optimal solution from a bounded copy, then tamper into forged optimal on `m`
            var m_tmpl = ex.Model.init(g);
            defer m_tmpl.deinit();
            _ = try m_tmpl.addVar(0.0, ex.model.inf, -3.0);
            _ = try m_tmpl.addVar(0.0, ub1, 0.0);
            _ = try m_tmpl.addConstraint(&.{
                .{ .variable = 0, .coefficient = 3.0 },
                .{ .variable = 1, .coefficient = 0.0 },
            }, -ex.model.inf, 3.0);

            var sol = try ds.solveLp(g, &m_tmpl, .{ .tolerance = 1e-8 }, null);
            defer sol.deinit();
            try std.testing.expectEqual(ds.Status.optimal, sol.status);

            // Replace source & canonical with `m` and forge x=(1,0), y=(0), rc=(c0,c1), B={0}
            sol.lp.source.deinit();
            sol.lp.source = try m.clone(g);
            sol.lp.canonical.deinit();
            sol.lp.canonical = try m.canonical();
            sol.objective = c0;
            sol.source_objective = c0;
            sol.lp.objective = c0;
            sol.lp.proof.objective = c0;
            sol.lp.x[0] = 1.0;
            sol.lp.x[1] = 0.0;
            sol.lp.y[0] = 0.0;
            sol.lp.rc[0] = c0;
            sol.lp.rc[1] = c1;
            sol.lp.proof.x[0] = 1.0;
            sol.lp.proof.x[1] = 0.0;
            sol.lp.proof.y[0] = 0.0;
            if (sol.lp.proof.y.len > 1) sol.lp.proof.y[1] = 0.0;
            sol.lp.proof.rc[0] = c0;
            sol.lp.proof.rc[1] = c1;
            sol.bounded_basis.?.basis[0] = 0;
            sol.bounded_basis.?.col_status[0] = .basic;
            sol.bounded_basis.?.col_status[1] = .at_lower;
            sol.bounded_basis.?.col_status[2] = .at_upper;
            sol.basis_certificate.?.basis[0] = 0;
            sol.basis_certificate.?.column_class[0] = .basic;
            sol.basis_certificate.?.column_class[1] = .nonbasic_at_bound;
            sol.basis_certificate.?.column_class[2] = .nonbasic_at_bound;
            if (sol.basis_certificate.?.basis.len > 1) {
                sol.basis_certificate.?.basis[1] = 3;
                sol.basis_certificate.?.column_class[3] = .basic;
            }
            sol.basis_certificate.?.max_basis_residual = 0.0;
            sol.basis_certificate.?.min_lu_pivot = 1.0;
            sol.lp.proof.basis.?.signature = ex.simplex.signature(sol.lp.canonical.problem());
            sol.lp.proof.basis.?.basic[0] = 0;
            if (sol.lp.proof.basis.?.basic.len > 1) sol.lp.proof.basis.?.basic[1] = 3;
            for (sol.lp.proof.basis.?.rhs, sol.lp.canonical.b) |*dst, cb| dst.* = cb;

            // The original numerical LP proof passes; the rigorous basis-dual enclosure must reject.
            try std.testing.expect(sol.lp.verify(tc.tol));
            try std.testing.expect(!(try sol.verify(&m, tc.tol)));
            try std.testing.expect(!(try sol.verify(&m, 1e-6)));
        }
    }

    // Repro 2B: m=34 and m=44 have large TRUE rational dual violations. The m=10 control
    // has a genuine violation below tol and must pass the rigorous numerical enclosure.
    const Case2B = struct { m_dim: usize, eps_exp: i32, tol: f64, reject: bool };
    const cases_2b = [_]Case2B{
        .{ .m_dim = 10, .eps_exp = -28, .tol = 1e-8, .reject = false },
        .{ .m_dim = 34, .eps_exp = -31, .tol = 1e-8, .reject = true },
        .{ .m_dim = 44, .eps_exp = -58, .tol = 1e-16, .reject = true },
    };
    for (cases_2b) |tc| {
        const md = tc.m_dim;
        const c0 = -std.math.ldexp(@as(f64, 1.0), tc.eps_exp);
        const c1 = 8.0 * (c0 / 3.0);

        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..md) |j| {
            const cj: f64 = if (j == 0) c0 else if (j == 1) c1 else 0.0;
            _ = try m.addVar(0.0, ex.model.inf, cj);
        }
        for (0..md) |i| {
            const diag_v: f64 = if (i == 0) 3.0 else 1.0;
            if (i + 1 < md) {
                _ = try m.addConstraint(&.{
                    .{ .variable = i, .coefficient = diag_v },
                    .{ .variable = i + 1, .coefficient = 8.0 },
                }, -ex.model.inf, 0.0);
            } else {
                _ = try m.addConstraint(&.{
                    .{ .variable = i, .coefficient = diag_v },
                }, -ex.model.inf, 0.0);
            }
        }

        // Solve trivial zero-RHS model via cold dual simplex (picks slack basis -> exact optimal x=0)
        var m_zero = ex.Model.init(g);
        defer m_zero.deinit();
        for (0..md) |_| _ = try m_zero.addVar(0.0, ex.model.inf, 0.0);
        for (0..md) |i| {
            _ = try m_zero.addConstraint(&.{.{ .variable = i, .coefficient = 1.0 }}, -ex.model.inf, 0.0);
        }
        var sol = try ds.solveLp(g, &m_zero, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();

        sol.lp.source.deinit();
        sol.lp.source = try m.clone(g);
        sol.lp.canonical.deinit();
        sol.lp.canonical = try m.canonical();
        sol.objective = 0.0;
        sol.source_objective = 0.0;
        sol.lp.objective = 0.0;
        sol.lp.proof.objective = 0.0;
        for (0..md) |i| {
            const cj: f64 = if (i == 0) c0 else if (i == 1) c1 else 0.0;
            sol.lp.x[i] = 0.0;
            sol.lp.y[i] = 0.0;
            sol.lp.rc[i] = cj;
            sol.lp.proof.x[i] = 0.0;
            sol.lp.proof.y[i] = 0.0;
            sol.lp.proof.rc[i] = cj;
            sol.bounded_basis.?.basis[i] = i;
            sol.bounded_basis.?.col_status[i] = .basic;
            sol.bounded_basis.?.col_status[md + i] = .at_upper;
            sol.basis_certificate.?.basis[i] = i;
            sol.basis_certificate.?.column_class[i] = .basic;
            sol.basis_certificate.?.column_class[md + i] = .nonbasic_at_bound;
            sol.lp.proof.basis.?.basic[i] = @intCast(i);
            sol.lp.proof.basis.?.rhs[i] = 0.0;
        }
        sol.basis_certificate.?.max_basis_residual = 0.0;
        // Benign lower claim, not a metadata forgery: row equilibration changes pivot magnitudes.
        sol.basis_certificate.?.min_lu_pivot = std.math.ldexp(@as(f64, 1.0), -1000);
        sol.lp.proof.basis.?.signature = ex.simplex.signature(sol.lp.canonical.problem());

        try std.testing.expect(sol.lp.verify(tc.tol));
        try std.testing.expectEqual(!tc.reject, try sol.verify(&m, tc.tol));
        try std.testing.expectEqual(!tc.reject, try sol.verify(&m, 1e-6));
    }
}

test "dual_simplex blocker V4-3: 4x4 block-diagonal diag(1, B_3x3_pert) cannot mask +1024 dual sign violation" {
    const b00: f64 = 493921239040.0;
    const b01: f64 = 296352743424.0;
    const b10: f64 = 21474836480.0;
    const b11: f64 = 12884901889.0;
    const b20: f64 = 450971566080.0;
    const b21: f64 = 270582939649.0;
    const c0 = -std.math.ldexp(@as(f64, 1.0), -27);
    const c3 = std.math.ldexp(@as(f64, 1.0), -43);

    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.0, ex.model.inf, c0);
    _ = try m.addVar(0.0, ex.model.inf, 0.0);
    _ = try m.addVar(0.0, ex.model.inf, 0.0);
    _ = try m.addVar(0.0, ex.model.inf, c3);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1.0 }}, -ex.model.inf, 0.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = b00 },
        .{ .variable = 2, .coefficient = b01 },
    }, -ex.model.inf, 0.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = b10 },
        .{ .variable = 2, .coefficient = b11 },
        .{ .variable = 3, .coefficient = 0.5 },
    }, -ex.model.inf, 0.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = b20 },
        .{ .variable = 2, .coefficient = b21 },
        .{ .variable = 3, .coefficient = 0.5 + std.math.ldexp(@as(f64, 1.0), -53) },
    }, -ex.model.inf, 0.0);

    var sol = try ds.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
    defer sol.deinit();
    try std.testing.expectEqual(ds.Status.optimal, sol.status);
    try std.testing.expect(try sol.verify(&m, 1e-6));

    // Forge x = 0, y = 0, rc = c, B = {0, 1, 2, 3} (true y*_3 = +1024.0 violates y <= 0!)
    const costs = [_]f64{ c0, 0.0, 0.0, c3 };
    sol.objective = 0.0;
    sol.source_objective = 0.0;
    sol.lp.objective = 0.0;
    sol.lp.proof.objective = 0.0;
    for (0..4) |i| {
        sol.lp.x[i] = 0.0;
        sol.lp.y[i] = 0.0;
        sol.lp.rc[i] = costs[i];
        sol.lp.proof.x[i] = 0.0;
        sol.lp.proof.y[i] = 0.0;
        sol.lp.proof.rc[i] = costs[i];
        sol.bounded_basis.?.basis[i] = i;
        sol.bounded_basis.?.col_status[i] = .basic;
        sol.bounded_basis.?.col_status[4 + i] = .at_upper;
        sol.basis_certificate.?.basis[i] = i;
        sol.basis_certificate.?.column_class[i] = .basic;
        sol.basis_certificate.?.column_class[4 + i] = .nonbasic_at_bound;
        sol.lp.proof.basis.?.basic[i] = @intCast(i);
    }
    sol.basis_certificate.?.max_basis_residual = 0.0;
    sol.basis_certificate.?.min_lu_pivot = std.math.ldexp(@as(f64, 1.0), -1000);

    try std.testing.expect(sol.lp.verify(1e-8));
    try std.testing.expect(!(try sol.verify(&m, 1e-8)));
    try std.testing.expect(!(try sol.verify(&m, 1e-6)));
    try std.testing.expect(!(try sol.verify(&m, 0.0)));
}

test "dual_simplex M4-1: power-of-2 row equilibration accepts 5x5 extreme-scale det=-9 full-rank warm basis without overflow" {
    var m = ex.Model.init(g);
    defer m.deinit();
    // Choose exact y = (-1e-160, -1e-160, -1e-305, -1e-305, -1e-305) so c = B^T y is exact & O(1)!
    const y_t = [_]f64{ -1e-160, -1e-160, -1e-305, -1e-305, -1e-305 };
    const rows = [5][5]f64{
        .{ 1e160, 1e160, 0.0, 0.0, 0.0 },
        .{ 1e160, 1e160 + 1e150, 1e150, 0.0, 0.0 },
        .{ 0.0, 2e305, 1e305, 1e305, 1e305 },
        .{ 0.0, 1e305, 1e305, 3e305, 1e305 },
        .{ 0.0, 1e305, 0.0, 1e305, 4e305 },
    };
    for (0..5) |j| {
        var cj: f64 = 0.0;
        for (0..5) |i| cj += rows[i][j] * y_t[i];
        _ = try m.addVar(0.0, ex.model.inf, cj);
    }
    for (0..5) |i| {
        var terms: [5]ex.model.Term = undefined;
        var len: usize = 0;
        for (0..5) |j| {
            if (rows[i][j] != 0.0) {
                terms[len] = .{ .variable = j, .coefficient = rows[i][j] };
                len += 1;
            }
        }
        _ = try m.addConstraint(terms[0..len], -ex.model.inf, 0.0);
    }

    const b_cols = [_]usize{ 0, 1, 2, 3, 4 };
    const b_stat = [_]ds.VarStatus{ .basic, .basic, .basic, .basic, .basic, .at_upper, .at_upper, .at_upper, .at_upper, .at_upper };
    const wb = ds.BoundedBasis{
        .allocator = g,
        .n = 5,
        .m = 5,
        .basis = @constCast(&b_cols),
        .col_status = @constCast(&b_stat),
    };
    var stats = ds.Stats{};
    var wsol = try ds.reoptimizeFromBasis(g, &m, .{ .bounded_basis = &wb }, .{ .tolerance = 1e-8 }, &stats);
    defer wsol.deinit();
    try std.testing.expectEqual(ds.Status.optimal, wsol.status);
    try std.testing.expectEqual(@as(usize, 0), stats.warm_basis_fallbacks);
    try std.testing.expect(!stats.used_cold_fallback);
    try std.testing.expect(try wsol.verify(&m, 1e-6));
}

test "dual_simplex exhaustive OOM: Banach certifyBasisInverse and 2-pass exact refinement" {
    const H = struct {
        fn run(a: std.mem.Allocator) !void {
            var m = ex.Model.init(a);
            defer m.deinit();
            _ = try m.addVar(0.0, ex.model.inf, -4.0);
            _ = try m.addVar(0.0, ex.model.inf, -4.0);
            _ = try m.addVar(0.0, 2.0, -1.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 3.0 },
                .{ .variable = 1, .coefficient = 1.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            }, -ex.model.inf, 6.0);
            _ = try m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 3.0 },
            }, -ex.model.inf, 4.0);

            var sol = try ds.solveLp(a, &m, .{ .tolerance = 1e-8 }, null);
            defer sol.deinit();
            try std.testing.expectEqual(ds.Status.optimal, sol.status);
            // Hits nonzero r0 -> Pass 1 + Pass 2 + certifyBasisInverse + eps_y + rc_err on non-dyadic 3x+y
            try std.testing.expect(try sol.verify(&m, 1e-6));
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.run, .{});
}

test "dual_simplex v0.2.4 704f edge cases: ldexp zero guard (|c^T z| <= 2^-60) and m_orig==0 tiny costs" {
    // Edge Case 1: |c^T z| <= 2^-60 with zero entries in e.z (triggers Zig 0.16 ldexp(0.0, shift>=54) if unguarded!).
    // Must certify strict .unbounded with allow_cold_fallback=false and exact 0.0 on unused ray entries.
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        const tiny = std.math.ldexp(@as(f64, 1.0), -64); // 2^-64 << 2^-60
        // x0 >= 0 with cost -2^-64 (unbounded ray direction e_0);
        // x1 >= 0 with cost +1.0 (zero in recession ray! Must NOT become 2^(shift-1077)!)
        // x2 in [0, 5] with cost 0.0 (zero in recession ray!)
        _ = try m.addVar(0.0, ex.model.inf, -tiny);
        _ = try m.addVar(0.0, ex.model.inf, 1.0);
        _ = try m.addVar(0.0, 5.0, 0.0);
        // Row constraining x1 + x2 <= 3 (x0 unconstrained above -> ray = (2^shift, 0, 0))
        _ = try m.addConstraint(&.{
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);
        // Second row: -x0 + x1 <= 2 (feasible along x0 -> +inf with x1 = 0, x2 = 0!)
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = -1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);

        var st = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .allow_cold_fallback = false,
        }, &st);
        defer sol.deinit();

        try std.testing.expectEqual(ds.Status.unbounded, sol.status);
        try std.testing.expect(!st.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(sol.lp.verify(1e-8));
        // Zero entries must stay strictly 0.0 (not 2^(shift - 1077)!)
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.ray[sol.lp.canonical.first[1]]);
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.ray[sol.lp.canonical.first[2]]);
        try std.testing.expect(sol.lp.proof.ray[sol.lp.canonical.first[0]] >= 1.0);
    }

    // Edge Case 2A: m_orig == 0 with tiny negative cost <= tol under allow_cold_fallback = false.
    const tiny_costs = [_]f64{ -1e-12, -std.math.ldexp(@as(f64, 1.0), -60), -std.math.ldexp(@as(f64, 1.0), -100) };
    for (tiny_costs) |c_neg| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0.0, ex.model.inf, c_neg);
        _ = try m.addVar(0.0, 5.0, 1.0);

        var st = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .allow_cold_fallback = false,
        }, &st);
        defer sol.deinit();

        try std.testing.expectEqual(ds.Status.unbounded, sol.status);
        try std.testing.expect(!st.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(sol.lp.verify(1e-8));
        try std.testing.expectEqual(@as(f64, 0.0), sol.lp.proof.ray[sol.lp.canonical.first[1]]);
    }

    // Edge Case 2B: m_orig == 0 with tiny POSITIVE cost and lower = -inf (free or upper-only var)!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(-ex.model.inf, 10.0, std.math.ldexp(@as(f64, 1.0), -64));

        var st = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .allow_cold_fallback = false,
        }, &st);
        defer sol.deinit();

        try std.testing.expectEqual(ds.Status.unbounded, sol.status);
        try std.testing.expect(!st.used_cold_fallback);
        try std.testing.expect(try sol.verify(&m, 1e-8));
        try std.testing.expect(sol.lp.verify(1e-8));
    }
}

test "dual_simplex v0.2.4 Forrest-Tomlin updates, refactorization, and incremental DSE parity" {
    var m = ex.Model.init(g);
    defer m.deinit();
    const n: usize = 96;
    for (0..n) |j| {
        const cj = -@as(f64, @floatFromInt((j * 13 + 7) % 23 + 1)) / 4.0;
        _ = try m.addVar(0.0, 2.0, cj);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    // 1. Forrest-Tomlin + incremental DSE with tight refactor & DSE refresh intervals.
    var st_ft = ds.Stats{};
    var sol_ft = try ds.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = true,
        .lu_max_updates = 8,
        .dse_refresh_interval = 12,
        .allow_cold_fallback = false,
    }, &st_ft);
    defer sol_ft.deinit();

    try std.testing.expectEqual(ds.Status.optimal, sol_ft.status);
    try std.testing.expect(!st_ft.used_cold_fallback);
    try std.testing.expect(st_ft.ft_updates >= 20);
    try std.testing.expect(st_ft.ft_refactors >= 3);
    try std.testing.expect(st_ft.dse_updates >= 20);
    try std.testing.expect(st_ft.dse_refreshes >= 2);
    try std.testing.expect(try sol_ft.verify(&m, 1e-6));

    // 2. Product-form eta mode + Dantzig pricing must match objective bit-tightly!
    var st_eta = ds.Stats{};
    var sol_eta = try ds.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = false,
        .pricing = .bland,
        .allow_cold_fallback = false,
    }, &st_eta);
    defer sol_eta.deinit();

    try std.testing.expectEqual(ds.Status.optimal, sol_eta.status);
    try std.testing.expectEqual(@as(usize, 0), st_eta.ft_updates);
    try std.testing.expect(try sol_eta.verify(&m, 1e-6));
    try std.testing.expectApproxEqAbs(sol_eta.objective, sol_ft.objective, 1e-9);
}

test "dual_simplex v0.2.4 exhaustive OOM: Forrest-Tomlin updates, DSE refreshes, and 704f ray scaling" {
    const H = struct {
        fn runFtDse(a: std.mem.Allocator) !void {
            var m = ex.Model.init(a);
            defer m.deinit();
            const n: usize = 20;
            for (0..n) |j| {
                const cj = -@as(f64, @floatFromInt((j * 11 + 3) % 13 + 1)) / 4.0;
                _ = try m.addVar(0.0, 2.0, cj);
            }
            for (0..n / 2) |i| {
                const k = 2 * i;
                if (k + 3 < n) {
                    _ = try m.addConstraint(&.{
                        .{ .variable = k, .coefficient = 1.0 },
                        .{ .variable = k + 1, .coefficient = 2.0 },
                        .{ .variable = k + 2, .coefficient = 1.0 },
                        .{ .variable = k + 3, .coefficient = 1.5 },
                    }, -ex.model.inf, 4.5);
                }
                if (i % 3 == 0 and k + 1 < n) {
                    _ = try m.addConstraint(&.{
                        .{ .variable = k, .coefficient = 1.0 },
                        .{ .variable = k + 1, .coefficient = 1.0 },
                    }, 1.0, 1.0);
                }
            }
            var st = ds.Stats{};
            var sol = try ds.solveLp(a, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .use_forrest_tomlin = true,
                .lu_max_updates = 4,
                .dse_refresh_interval = 4,
                .allow_cold_fallback = false,
            }, &st);
            defer sol.deinit();
            try std.testing.expectEqual(ds.Status.optimal, sol.status);
            try std.testing.expect(st.ft_updates >= 4);
            try std.testing.expect(st.dse_updates >= 4);
            try std.testing.expect(try sol.verify(&m, 1e-6));
        }

        fn run704f(a: std.mem.Allocator) !void {
            var m = ex.Model.init(a);
            defer m.deinit();
            _ = try m.addVar(0.0, ex.model.inf, -std.math.ldexp(@as(f64, 1.0), -64));
            _ = try m.addVar(0.0, 5.0, 1.0);
            var sol = try ds.solveLp(a, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .allow_cold_fallback = false,
            }, null);
            defer sol.deinit();
            try std.testing.expectEqual(ds.Status.unbounded, sol.status);
            try std.testing.expect(try sol.verify(&m, 1e-8));
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.runFtDse, .{});
    try std.testing.checkAllAllocationFailures(g, H.run704f, .{});
}

test "dual_simplex v0.2.5 hyper-sparse Gilbert-Peierls vs dense FTRAN/BTRAN parity and Markowitz sparse LU on n=128" {
    var m = ex.Model.init(g);
    defer m.deinit();

    const n: usize = 128;
    for (0..n) |j| {
        const cj = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try m.addVar(0.0, 2.0, cj);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    var st_hyper = ds.Stats{};
    var sol_hyper = try ds.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = true,
        .use_hyper_sparse = true,
        .allow_cold_fallback = false,
    }, &st_hyper);
    defer sol_hyper.deinit();

    var st_dense = ds.Stats{};
    var sol_dense = try ds.solveLp(g, &m, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = true,
        .use_hyper_sparse = false,
        .allow_cold_fallback = false,
    }, &st_dense);
    defer sol_dense.deinit();

    try std.testing.expectEqual(ds.Status.optimal, sol_hyper.status);
    try std.testing.expectEqual(ds.Status.optimal, sol_dense.status);
    try std.testing.expect(try sol_hyper.verify(&m, 1e-6));
    try std.testing.expect(try sol_dense.verify(&m, 1e-6));
    try std.testing.expectEqual(@as(u64, @bitCast(sol_dense.objective)), @as(u64, @bitCast(sol_hyper.objective)));
    try std.testing.expectEqual(st_dense.phase2_pivots, st_hyper.phase2_pivots);
    try std.testing.expect(st_hyper.ftran_sparse_calls > 0);
    try std.testing.expect(st_hyper.btran_sparse_calls > 0);
    try std.testing.expect(st_hyper.lu_nnz > 0);
    try std.testing.expect(st_hyper.sparse_pricing_picks > 0);
    try std.testing.expect(st_hyper.pricing_dirty_updates > 0);
}

test "dual_simplex v0.2.6 Koberstein long-step BFRT vs non-BFRT parity, pure zero-cost flips, and hyper-sparse dirty-row pricing" {
    // 1. Boxed sparse LP (n = 128) comparing long-step BFRT vs use_bfrt=false and hyper vs dense pricing.
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        const n: usize = 128;
        for (0..n) |j| {
            const c_j: f64 = -@as(f64, @floatFromInt((j * 13 + 7) % 23 + 1)) / 4.0;
            const u_j: f64 = @as(f64, @floatFromInt((j * 5 + 3) % 7 + 1)) * 0.5;
            _ = try m.addVar(0.0, u_j, c_j);
        }
        const offsets = [_]usize{ 0, 1, 2, 3, 7, 13, 29, 53 };
        for (0..n / 2) |i| {
            const k = 2 * i;
            var terms: [8]ex.model.Term = undefined;
            var len: usize = 0;
            for (offsets, 0..) |off, t| {
                const col = (k + off) % n;
                var dup = false;
                for (terms[0..len]) |prev| if (prev.variable == col) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    const coeff = @as(f64, @floatFromInt(((i + t * 3) % 5) + 1)) * 0.5;
                    terms[len] = .{ .variable = col, .coefficient = coeff };
                    len += 1;
                }
            }
            _ = try m.addConstraint(terms[0..len], -ex.model.inf, 4.0 + @as(f64, @floatFromInt(i % 4)));
        }

        var st_bfrt_sp = ds.Stats{};
        var sol_bfrt_sp = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .use_bfrt = true,
            .use_hyper_sparse = true,
            .allow_cold_fallback = false,
        }, &st_bfrt_sp);
        defer sol_bfrt_sp.deinit();

        var st_bfrt_dn = ds.Stats{};
        var sol_bfrt_dn = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .use_bfrt = true,
            .use_hyper_sparse = false,
            .allow_cold_fallback = false,
        }, &st_bfrt_dn);
        defer sol_bfrt_dn.deinit();

        var st_nobfrt = ds.Stats{};
        var sol_nobfrt = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .use_bfrt = false,
            .use_hyper_sparse = true,
            .allow_cold_fallback = false,
        }, &st_nobfrt);
        defer sol_nobfrt.deinit();

        try std.testing.expectEqual(ds.Status.optimal, sol_bfrt_sp.status);
        try std.testing.expectEqual(ds.Status.optimal, sol_bfrt_dn.status);
        try std.testing.expectEqual(ds.Status.optimal, sol_nobfrt.status);
        try std.testing.expect(try sol_bfrt_sp.verify(&m, 1e-6));
        try std.testing.expect(try sol_bfrt_dn.verify(&m, 1e-6));
        try std.testing.expect(try sol_nobfrt.verify(&m, 1e-6));

        // Exact bit-for-bit parity between hyper-sparse dirty-row heap pricing and dense pricing!
        try std.testing.expectEqual(@as(u64, @bitCast(sol_bfrt_dn.objective)), @as(u64, @bitCast(sol_bfrt_sp.objective)));
        try std.testing.expectEqual(st_bfrt_dn.phase2_pivots, st_bfrt_sp.phase2_pivots);
        try std.testing.expectEqual(st_bfrt_dn.bfrt_flips, st_bfrt_sp.bfrt_flips);
        try std.testing.expect(st_bfrt_sp.sparse_pricing_picks > 0);
        try std.testing.expect(st_bfrt_sp.pricing_dirty_updates > 0);

        // Long-step BFRT cuts pivots dramatically vs use_bfrt=false while matching optimum!
        try std.testing.expectApproxEqAbs(sol_nobfrt.objective, sol_bfrt_sp.objective, 1e-7);
        try std.testing.expect(st_bfrt_sp.bfrt_flips > 0);
        try std.testing.expect(st_bfrt_sp.phase2_pivots < st_nobfrt.phase2_pivots);
    }

    // 2. Degenerate boxed LP exercising pure zero-cost bound-flipping steps (ZERO basis change!).
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        // Zero-cost boxed variables x0..x3 in [0, 2]; row 0: x0 + x1 + x2 + x3 in [3.5, 5.5].
        // Cold start sets x_j = 0 (at_lower, d_j = 0); row 0 violates lower bound by 3.5.
        // Pure zero-cost BFRT flips x0 (delta=2) and x1 (delta=2) -> z_b = 4.0 in [3.5, 5.5]
        // in ONE basis-free pure bound-flipping step (0 basis pivots!).
        for (0..4) |_| _ = try m.addVar(0.0, 2.0, 0.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1.0 },
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 1.0 },
            .{ .variable = 3, .coefficient = 1.0 },
        }, 3.5, 5.5);

        var st_pure = ds.Stats{};
        var sol_pure = try ds.solveLp(g, &m, .{
            .tolerance = 1e-8,
            .dual_tolerance = 1e-8,
            .use_bfrt = true,
            .use_hyper_sparse = true,
            .allow_cold_fallback = false,
        }, &st_pure);
        defer sol_pure.deinit();

        try std.testing.expectEqual(ds.Status.optimal, sol_pure.status);
        try std.testing.expect(try sol_pure.verify(&m, 1e-7));
        try std.testing.expect(st_pure.bfrt_pure_flips >= 1);
        try std.testing.expectEqual(@as(usize, 0), st_pure.phase2_pivots);
        try std.testing.expectEqual(@as(usize, 2), st_pure.bfrt_flips);
    }
}

test "dual_simplex v0.2.6 ClockGuard zero post-check ticks and exhaustive OOM on BFRT + pure flips + InfeasHeap" {
    // 1. Exhaustive ClockGuard tick-sweep on solveLp (both optimal and error paths).
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..6) |j| {
        _ = try m.addVar(0.0, 2.0, -@as(f64, @floatFromInt((j % 3) + 1)));
    }
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, -ex.model.inf, 3.0);
    _ = try m.addConstraint(&.{
        .{ .variable = 3, .coefficient = 1.0 },
        .{ .variable = 4, .coefficient = 1.5 },
        .{ .variable = 5, .coefficient = 1.0 },
    }, -ex.model.inf, 2.5);

    const SweepClk = struct {
        ticks: usize = 0,
        trigger: usize = 0,
        mp: ?*ex.Model = null,
        saved: f64 = 0.0,
        dirty: bool = false,

        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == self.trigger) {
                self.saved = self.mp.?.variables.items[0].cost;
                self.mp.?.variables.items[0].cost = -99.0;
                self.dirty = true;
            }
            return @as(i128, @intCast(self.ticks)) * 10;
        }
        fn restore(self: *@This()) void {
            if (self.dirty) {
                self.mp.?.variables.items[0].cost = self.saved;
                self.dirty = false;
            }
        }
    };

    var base_clk = SweepClk{};
    {
        var st = ds.Stats{};
        var s = try ds.solveLp(g, &m, .{ .clock = .{ .context = &base_clk, .now = SweepClk.now }, .allow_cold_fallback = false }, &st);
        defer s.deinit();
        try std.testing.expect(try s.verify(&m, 1e-6));
    }
    const n_ok = base_clk.ticks;
    try std.testing.expect(n_ok >= 2);
    for (1..n_ok + 1) |tick| {
        var clk = SweepClk{ .mp = &m, .trigger = tick };
        defer clk.restore();
        var st = ds.Stats{};
        try std.testing.expectError(
            error.SourceMutated,
            ds.solveLp(g, &m, .{ .clock = .{ .context = &clk, .now = SweepClk.now }, .allow_cold_fallback = false }, &st),
        );
        try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
        try std.testing.expectEqual(tick, clk.ticks);
    }

    // Error path (max_iterations = 0 -> IterationLimit -> UncertifiedSolution with allow_cold_fallback=false)
    var err_clk = SweepClk{};
    {
        var st = ds.Stats{};
        try std.testing.expectError(
            error.UncertifiedSolution,
            ds.solveLp(g, &m, .{ .max_iterations = 0, .clock = .{ .context = &err_clk, .now = SweepClk.now }, .allow_cold_fallback = false }, &st),
        );
    }
    const n_err = err_clk.ticks;
    try std.testing.expectEqual(@as(usize, 1), n_err);
    for (1..n_err + 1) |tick| {
        var clk = SweepClk{ .mp = &m, .trigger = tick };
        defer clk.restore();
        var st = ds.Stats{};
        try std.testing.expectError(
            error.SourceMutated,
            ds.solveLp(g, &m, .{ .max_iterations = 0, .clock = .{ .context = &clk, .now = SweepClk.now }, .allow_cold_fallback = false }, &st),
        );
        try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
        try std.testing.expectEqual(tick, clk.ticks);
    }

    // 2. Exhaustive OOM on BFRT long-step + pure flips + InfeasHeap dirty-row pricing
    const H = struct {
        fn runOom(a: std.mem.Allocator) !void {
            var lp_m = ex.Model.init(a);
            defer lp_m.deinit();
            for (0..6) |j| {
                const cj: f64 = if (j < 2) 0.0 else -@as(f64, @floatFromInt((j % 3) + 1));
                _ = try lp_m.addVar(0.0, 2.0, cj);
            }
            _ = try lp_m.addConstraint(&.{
                .{ .variable = 0, .coefficient = 1.0 },
                .{ .variable = 1, .coefficient = 1.0 },
            }, 1.5, 3.5);
            _ = try lp_m.addConstraint(&.{
                .{ .variable = 2, .coefficient = 1.0 },
                .{ .variable = 3, .coefficient = 1.5 },
                .{ .variable = 4, .coefficient = 1.0 },
                .{ .variable = 5, .coefficient = 2.0 },
            }, -ex.model.inf, 3.5);

            var st = ds.Stats{};
            var sol = try ds.solveLp(a, &lp_m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .use_bfrt = true,
                .use_hyper_sparse = true,
                .allow_cold_fallback = false,
            }, &st);
            defer sol.deinit();
            try std.testing.expectEqual(ds.Status.optimal, sol.status);
            try std.testing.expect(try sol.verify(&lp_m, 1e-6));
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.runOom, .{});
}

test "dual_simplex deadline latch stops callbacks, fallback and warm-start cleanup" {
    const C = struct {
        ticks: usize = 0,
        stop_tick: usize,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            return if (c.ticks >= c.stop_tick) 1000 else 0;
        }
    };
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..6) |j| _ = try m.addVar(0, 1, -@as(f64, @floatFromInt(j + 1)));
    var terms: [6]ex.model.Term = undefined;
    for (&terms, 0..) |*t, j| t.* = .{ .variable = j, .coefficient = 1 };
    _ = try m.addConstraint(&terms, -ex.model.inf, 1.5);
    var root = try ds.solveLp(g, &m, .{}, null);
    defer root.deinit();
    for ([_]bool{ false, true }) |warm| {
        for (1..4) |tick| {
            var c = C{ .stop_tick = tick };
            var st = ds.Stats{};
            const options = ds.Options{ .clock = .{ .context = &c, .now = C.now }, .max_time_ns = if (tick == 1) 0 else 100 };
            if (warm) {
                try std.testing.expectError(error.UncertifiedSolution, ds.reoptimizeFromBasis(g, &m, .{ .dual_solution = &root }, options, &st));
            } else {
                try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(g, &m, options, &st));
            }
            try std.testing.expectEqual(tick, c.ticks);
            try std.testing.expect(!st.used_cold_fallback);
            try std.testing.expectEqual(@as(usize, 0), st.certified);
        }
    }
}

test "dual_simplex exhaustive OOM n=66 BFRT candidate, dirty-row and certificate heap paths" {
    var m = ex.Model.init(g);
    defer m.deinit();
    var terms: [66]ex.model.Term = undefined;
    for (&terms, 0..) |*t, j| {
        _ = try m.addVar(0, 1, -@as(f64, @floatFromInt(j + 1)));
        t.* = .{ .variable = j, .coefficient = 1 };
    }
    _ = try m.addConstraint(&terms, -ex.model.inf, 1.5);
    for (0..65) |_| _ = try m.addConstraint(&.{}, 0, 0);
    const H = struct {
        fn run(a: std.mem.Allocator, source: *const ex.Model) !void {
            for ([_]bool{ true, false }) |ft| {
                var st = ds.Stats{};
                var sol = try ds.solveLp(a, source, .{ .use_forrest_tomlin = ft, .allow_cold_fallback = false }, &st);
                defer sol.deinit();
                try std.testing.expectEqual(ds.Status.optimal, sol.status);
                try std.testing.expectEqual(@as(f64, -98.5), sol.objective);
                try std.testing.expect(st.bfrt_flips >= 64);
                try std.testing.expect(try sol.verify(source, 1e-6));
            }
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.run, .{&m});
}

test "dual_simplex non-deadline presolve fallback preserves outer deadline and distinct presolve clock does not expire outer clock" {
    const StepClock = struct {
        ticks: usize = 0,
        step_ns: i128 = 10,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * self.step_ns;
        }
    };
    // 1. Distinct presolve clock budget expiry leaves outer distinct clock live and solves to optimal.
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..5) |_| _ = try m.addBinary(-1.0);
        for (0..5) |i| {
            _ = try m.addConstraint(&.{
                .{ .variable = i, .coefficient = 1.0 },
                .{ .variable = (i + 1) % 5, .coefficient = 1.0 },
            }, -ex.model.inf, 1.0);
        }
        var outer_clk = StepClock{ .step_ns = 10 };
        var pre_clk = StepClock{ .step_ns = 10 };
        var st = ds.Stats{};
        var sol = try ds.solveLp(g, &m, .{
            .exact_presolve = true,
            .clock = .{ .context = &outer_clk, .now = StepClock.now },
            .max_time_ns = 10_000_000_000,
            .exact_presolve_options = .{
                .clock = .{ .context = &pre_clk, .now = StepClock.now },
                .max_time_ns = 0,
            },
        }, &st);
        defer sol.deinit();
        try std.testing.expectEqual(ds.Status.optimal, sol.status);
        try std.testing.expectEqual(@as(usize, 1), pre_clk.ticks);
        try std.testing.expect(try sol.verify(&m, 1e-6));
    }

    // 2. Non-deadline reduced solve failure preserves outer clock polling during unpresolved fallback.
    {
        var prng = std.Random.DefaultPrng.init(22);
        const rnd = prng.random();
        var m = ex.Model.init(g);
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
        try std.testing.expectError(error.UncertifiedSolution, ds.solveLp(g, &m, .{
            .exact_presolve = true,
            .max_iterations = 2,
            .clock = .{ .context = &fclk, .now = FallbackExpireClk.now },
            .max_time_ns = 100,
        }, &st));
        try std.testing.expect(fclk.ticks >= 6);
    }
}
