const std = @import("std");
const ex = @import("root.zig");
const zh = ex.exact_zero_half;
const mir = ex.exact_mir;
const aggr = ex.exact_aggr_cuts;
const milp = ex.milp;
const g = std.testing.allocator;

/// Builds a 5-cycle odd-hole set-packing MILP (x_0..x_4 in {0, 1}, x_i + x_{i+1} <= 1).
/// At the LP optimum x_lp = (0.5, 0.5, 0.5, 0.5, 0.5), BOTH 1-row MIR and 2-row aggregated MIR
/// emit ZERO cuts, while `{0, 1/2}`-CG derives the exact facet x_0 + x_1 + x_2 + x_3 + x_4 <= 2!
fn buildOddCycleModel(a: std.mem.Allocator, cycle_len: usize) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    for (0..cycle_len) |_| {
        _ = try m.addBinary(-1.0);
    }
    for (0..cycle_len) |i| {
        _ = try m.addConstraint(&.{
            .{ .variable = i, .coefficient = 1.0 },
            .{ .variable = (i + 1) % cycle_len, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
    }
    owned = false;
    return m;
}

/// Builds a non-bipartite matching MILP with two triangles K_3 connected by a bridge edge:
/// vertices 0,1,2 (triangle A: edges 0,1,2) and 3,4,5 (triangle B: edges 3,4,5), bridge edge 6=(2,3).
/// Bridge weight is small (-0.2) while triangle edge weights are -1.0, so LP sets triangle edges
/// to 0.5 and bridge edge 6 to 0.0! Both 1-row MIR and 2-row aggregated MIR emit 0 cuts, while
/// `{0, 1/2}`-CG eliminates the odd-parity bridge edge via `.lower_half` to derive BOTH exact
/// Edmonds blossom inequalities: x0+x1+x2 <= 1 and x3+x4+x5 <= 1!
fn buildBlossomMatchingModel(a: std.mem.Allocator) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    // 6 triangle edges + 1 bridge edge
    for (0..6) |_| _ = try m.addBinary(-1.0);
    _ = try m.addBinary(-0.2); // edge 6 = bridge (2, 3)

    // Degree constraints <= 1 for vertices 0..5:
    // v0: e0 + e2 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1.0 }, .{ .variable = 2, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    // v1: e0 + e1 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1.0 }, .{ .variable = 1, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    // v2: e1 + e2 + e6 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1.0 }, .{ .variable = 2, .coefficient = 1.0 }, .{ .variable = 6, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    // v3: e3 + e5 + e6 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 3, .coefficient = 1.0 }, .{ .variable = 5, .coefficient = 1.0 }, .{ .variable = 6, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    // v4: e3 + e4 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 3, .coefficient = 1.0 }, .{ .variable = 4, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    // v5: e4 + e5 <= 1
    _ = try m.addConstraint(&.{ .{ .variable = 4, .coefficient = 1.0 }, .{ .variable = 5, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
    owned = false;
    return m;
}

/// Multi-component coupled odd-cycle packing MILP where 1-row MIR and 2-row aggregated MIR emit 0 cuts
/// on every odd cycle, while `{0, 1/2}`-CG cuts close all odd-cycle gaps at the root!
fn buildMultiOddCycleMilp(a: std.mem.Allocator, cycles: usize) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    const k: usize = 5;
    for (0..cycles) |c| {
        for (0..k) |v| {
            const w = -@as(f64, @floatFromInt(((c * 7 + v * 3) % 5) + 4)) / 4.0;
            _ = try m.addBinary(w);
        }
    }
    for (0..cycles) |c| {
        const base = c * k;
        for (0..k) |v| {
            _ = try m.addConstraint(&.{
                .{ .variable = base + v, .coefficient = 1.0 },
                .{ .variable = base + ((v + 1) % k), .coefficient = 1.0 },
            }, -ex.model.inf, 1.0);
        }
    }
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(a);
    for (0..cycles * k) |j| {
        try terms.append(a, .{ .variable = j, .coefficient = 1.0 });
    }
    _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(cycles * 2)) - 0.5);
    owned = false;
    return m;
}

test "exact_zero_half derives 5-cycle & 7-cycle odd-hole cuts where 1-row MIR and 2-row aggr emit 0 cuts" {
    for ([_]usize{ 5, 7 }) |clen| {
        var m = try buildOddCycleModel(g, clen);
        defer m.deinit();

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, lp.status);
        try std.testing.expectApproxEqAbs(-@as(f64, @floatFromInt(clen)) / 2.0, lp.objective, 1e-8);

        // Confirm BOTH 1-row MIR and 2-row aggregated MIR find ZERO cuts at x_lp = (0.5, ..., 0.5).
        {
            var m_mir = try m.clone(g);
            defer m_mir.deinit();
            var st_m = mir.Stats{};
            try std.testing.expectEqual(@as(usize, 0), try mir.separate(&m_mir, &lp, 8, .{}, &st_m));
        }
        {
            var m_ag = try m.clone(g);
            defer m_ag.deinit();
            var st_a = aggr.Stats{};
            try std.testing.expectEqual(@as(usize, 0), try aggr.separate(&m_ag, &lp, 8, .{}, &st_a));
        }

        // Exact `{0, 1/2}`-CG finds the exact odd-hole facet sum x_i <= (clen - 1)/2 in 1 GF(2) pass!
        var st_zh = zh.Stats{};
        const added = try zh.separate(&m, &lp, 8, .{}, &st_zh);
        try std.testing.expectEqual(@as(usize, 1), added);
        try std.testing.expectEqual(@as(usize, 1), st_zh.admitted);
        try std.testing.expect(st_zh.gf2_passes >= 1);

        var lp2 = try m.solveLp(.{});
        defer lp2.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, lp2.status);
        try std.testing.expectApproxEqAbs(-@as(f64, @floatFromInt(clen / 2)), lp2.objective, 1e-8);
    }
}

test "exact_zero_half derives Edmonds blossom cuts (.lower_half), upper-bound parity (.upper_half), equality odd cycles, and dyadic scaled rows" {
    // 1. Blossom matching with zero-valued bridge edge (tests `.lower_half` parity fix).
    {
        var m = try buildBlossomMatchingModel(g);
        defer m.deinit();
        var lp = try m.solveLp(.{});
        defer lp.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -3.0), lp.objective, 1e-8);

        var m_mir = try m.clone(g);
        defer m_mir.deinit();
        var st_m = mir.Stats{};
        try std.testing.expectEqual(@as(usize, 0), try mir.separate(&m_mir, &lp, 8, .{}, &st_m));

        var m_ag = try m.clone(g);
        defer m_ag.deinit();
        var st_a = aggr.Stats{};
        try std.testing.expectEqual(@as(usize, 0), try aggr.separate(&m_ag, &lp, 8, .{}, &st_a));

        const refs = [_]zh.RowRef{
            .{ .row = 0, .sign = .upper },
            .{ .row = 1, .sign = .upper },
            .{ .row = 2, .sign = .upper },
        };
        var proof = try zh.deriveSubset(g, &m, &refs, lp.x, .{}, null);
        defer proof.deinit();
        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(zh.BoundAdjust.lower_half, proof.adjusts[6]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[0]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[1]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[2]);
        try std.testing.expectEqual(@as(i128, 0), proof.int_coeffs[6]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_rhs);

        var st = zh.Stats{};
        const added = try zh.separate(&m, &lp, 8, .{}, &st);
        try std.testing.expect(added >= 2);

        var lp2 = try m.solveLp(.{});
        defer lp2.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -2.2), lp2.objective, 1e-8);
    }

    // 2. Upper-bound tight variable (x3 = 1, odd upper bound flips effective RHS parity from even 4 -> odd 5!).
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-1.0);
        _ = try m.addBinary(-1.0);
        _ = try m.addBinary(-1.0);
        _ = try m.addBinary(-2.0);
        // Row 0: x0 + x1 + x3 <= 2, Row 1: x1 + x2 <= 1, Row 2: x2 + x0 <= 1.
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1.0 }, .{ .variable = 1, .coefficient = 1.0 }, .{ .variable = 3, .coefficient = 1.0 } }, -ex.model.inf, 2.0);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1.0 }, .{ .variable = 2, .coefficient = 1.0 } }, -ex.model.inf, 1.0);
        _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1.0 }, .{ .variable = 0, .coefficient = 1.0 } }, -ex.model.inf, 1.0);

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -3.5), lp.objective, 1e-8);

        var st = zh.Stats{};
        const added = try zh.separate(&m, &lp, 8, .{}, &st);
        try std.testing.expectEqual(@as(usize, 1), added);

        var lp2 = try m.solveLp(.{});
        defer lp2.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -3.0), lp2.objective, 1e-8);
    }

    // 3. Odd-cycle equality system (x0+x1=1, x1+x2=1, x2+x0=1): proves infeasibility at root!
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..3) |_| _ = try m.addBinary(-1.0);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1.0 }, .{ .variable = 1, .coefficient = 1.0 } }, 1.0, 1.0);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1.0 }, .{ .variable = 2, .coefficient = 1.0 } }, 1.0, 1.0);
        _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1.0 }, .{ .variable = 0, .coefficient = 1.0 } }, 1.0, 1.0);

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, lp.status);

        var st = zh.Stats{};
        const added = try zh.separate(&m, &lp, 8, .{}, &st);
        try std.testing.expectEqual(@as(usize, 2), added); // both x0+x1+x2 <= 1 AND -x0-x1-x2 <= -2!

        var lp2 = try m.solveLp(.{});
        defer lp2.deinit();
        try std.testing.expectEqual(ex.simplex.Status.infeasible, lp2.status);
    }

    // 4. Dyadic fractional row scaling (`0.5*x0 + 0.5*x1 <= 0.5` => `row_scale = 2`) + negative odd RHS `@divFloor(-3, 2) == -2`.
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..3) |_| _ = try m.addBinary(1.0);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 0.5 }, .{ .variable = 1, .coefficient = 0.5 } }, 0.5, ex.model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 0.5 }, .{ .variable = 2, .coefficient = 0.5 } }, 0.5, ex.model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 0.5 }, .{ .variable = 0, .coefficient = 0.5 } }, 0.5, ex.model.inf);

        const x_lp = [_]f64{ 0.5, 0.5, 0.5 };
        const refs = [_]zh.RowRef{
            .{ .row = 0, .sign = .lower },
            .{ .row = 1, .sign = .lower },
            .{ .row = 2, .sign = .lower },
        };
        var proof = try zh.deriveSubset(g, &m, &refs, &x_lp, .{}, null);
        defer proof.deinit();
        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(i128, 2), proof.row_scales[0]);
        try std.testing.expectEqual(@as(i128, -3), proof.adj_rhs);
        try std.testing.expectEqual(@as(i128, -2), proof.int_rhs); // @divFloor(-3, 2) == -2!
        try std.testing.expectEqual(@as(i128, -1), proof.int_coeffs[0]);
    }
}

test "exact_zero_half rejects every adversarial proof forgery, -0.0 mutation, and exhaustive ClockGuard tick sweep" {
    var m = try buildOddCycleModel(g, 5);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();

    const refs = [_]zh.RowRef{
        .{ .row = 0, .sign = .upper },
        .{ .row = 1, .sign = .upper },
        .{ .row = 2, .sign = .upper },
        .{ .row = 3, .sign = .upper },
        .{ .row = 4, .sign = .upper },
    };
    var proof = try zh.deriveSubset(g, &m, &refs, lp.x, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // 1. Non-increasing / duplicate row indices
    {
        const saved = proof.rows[1];
        proof.rows[1] = proof.rows[0];
        try std.testing.expect(!(try proof.verify(&m)));
        proof.rows[1] = saved;
    }
    // 2. Tampered row_scale
    {
        proof.row_scales[0] = 2;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.row_scales[0] = 0;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.row_scales[0] = 1;
    }
    // 3. Tampered bound adjust on even variable
    {
        proof.adjusts[0] = .lower_half;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.adjusts[0] = .none;
    }
    // 4. Tampered adj_rhs (even) & int_rhs
    {
        proof.adj_rhs = 4;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.adj_rhs = 5;

        proof.int_rhs = 1;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.int_rhs = 2;
    }
    // 5. Tampered norm_gcd
    {
        proof.norm_gcd = 2;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.norm_gcd = 1;
    }
    // 6. Tampered terms / -0.0 rejection
    {
        proof.terms[0].coefficient = 2.0;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.terms[0].coefficient = 1.0;

        const saved_rhs = proof.rhs;
        proof.rhs = -0.0;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.rhs = saved_rhs;
    }
    // 7. Mutated live model rejected by matches / verify
    {
        m.variables.items[0].cost = -0.0;
        try std.testing.expect(!(try proof.verify(&m)));
        m.variables.items[0].cost = -1.0;
        try std.testing.expect(try proof.verify(&m));
    }

    // 8. Exhaustive ClockGuard tick-sweep across EVERY tick 1..N (persistent & transient on m & x_lp,
    //    success path, error path, AND separateVerifiedOnOriginal) proving ZERO post-check Clock.now ticks!
    const Target = enum { none, model_persist, model_transient, xlp_persist, xlp_transient };
    const SweepClock = struct {
        ticks: usize = 0,
        trigger_tick: usize = 0,
        target: Target = .none,
        model_ptr: ?*ex.Model = null,
        x_ptr: ?[]f64 = null,
        mutated_model: bool = false,
        mutated_x: bool = false,
        saved_cost: f64 = 0.0,
        saved_x0: f64 = 0.0,

        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == self.trigger_tick) {
                switch (self.target) {
                    .none => {},
                    .model_persist, .model_transient => {
                        const mp = self.model_ptr.?;
                        self.saved_cost = mp.variables.items[0].cost;
                        mp.variables.items[0].cost = -9.5;
                        self.mutated_model = true;
                    },
                    .xlp_persist, .xlp_transient => {
                        const xp = self.x_ptr.?;
                        self.saved_x0 = xp[0];
                        xp[0] = 0.75;
                        self.mutated_x = true;
                    },
                }
            } else if (self.ticks == self.trigger_tick + 1) {
                if (self.target == .model_transient and self.mutated_model) {
                    self.model_ptr.?.variables.items[0].cost = self.saved_cost;
                    self.mutated_model = false;
                } else if (self.target == .xlp_transient and self.mutated_x) {
                    self.x_ptr.?[0] = self.saved_x0;
                    self.mutated_x = false;
                }
            }
            return @as(i128, @intCast(self.ticks)) * 10;
        }

        fn restore(self: *@This()) void {
            if (self.mutated_model) {
                self.model_ptr.?.variables.items[0].cost = self.saved_cost;
                self.mutated_model = false;
            }
            if (self.mutated_x) {
                self.x_ptr.?[0] = self.saved_x0;
                self.mutated_x = false;
            }
        }
    };

    // 8a. Success path deriveSubset tick sweep
    var base_clk = SweepClock{};
    var base_st = zh.Stats{};
    {
        var p0 = try zh.deriveSubset(
            g,
            &m,
            &refs,
            lp.x,
            .{ .clock = .{ .context = &base_clk, .now = SweepClock.now } },
            &base_st,
        );
        defer p0.deinit();
        try std.testing.expect(try p0.verify(&m));
    }
    const n_ticks = base_clk.ticks;
    try std.testing.expectEqual(@as(usize, 4), n_ticks);
    try std.testing.expectEqual(@as(u64, 10), base_st.derive_ns);
    try std.testing.expectEqual(@as(u64, 10), base_st.verify_ns);

    for ([_]Target{ .model_persist, .model_transient, .xlp_persist, .xlp_transient }) |mode| {
        for (1..n_ticks + 1) |tick| {
            var clk = SweepClock{ .model_ptr = &m, .x_ptr = lp.x, .target = mode, .trigger_tick = tick };
            defer clk.restore();
            var st = zh.Stats{};
            try std.testing.expectError(
                error.SourceMutated,
                zh.deriveSubset(g, &m, &refs, lp.x, .{ .clock = .{ .context = &clk, .now = SweepClock.now } }, &st),
            );
            try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
            try std.testing.expectEqual(tick, clk.ticks);
        }
    }

    // 8b. Error path (NoViolation at integer point) tick sweep
    var x_int = [_]f64{ 1.0, 0.0, 1.0, 0.0, 0.0 };
    var err_clk = SweepClock{};
    var err_st = zh.Stats{};
    try std.testing.expectError(
        error.NoViolation,
        zh.deriveSubset(g, &m, &refs, &x_int, .{ .clock = .{ .context = &err_clk, .now = SweepClock.now } }, &err_st),
    );
    const n_err = err_clk.ticks;
    try std.testing.expectEqual(@as(usize, 1), n_err);
    for ([_]Target{ .model_persist, .xlp_persist }) |mode| {
        for (1..n_err + 1) |tick| {
            var clk = SweepClock{ .model_ptr = &m, .x_ptr = &x_int, .target = mode, .trigger_tick = tick };
            defer clk.restore();
            var st = zh.Stats{};
            try std.testing.expectError(
                error.SourceMutated,
                zh.deriveSubset(g, &m, &refs, &x_int, .{ .clock = .{ .context = &clk, .now = SweepClock.now } }, &st),
            );
            try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
            try std.testing.expectEqual(tick, clk.ticks);
        }
    }

    // 8c. separateVerifiedOnOriginal tick sweep across EVERY tick 1..N_sep
    var sep_base_clk = SweepClock{};
    const n_sep = blk: {
        var tm = try m.clone(g);
        defer tm.deinit();
        var st = zh.Stats{};
        const added = try zh.separateVerifiedOnOriginal(
            &tm,
            &m,
            &lp,
            8,
            .{ .clock = .{ .context = &sep_base_clk, .now = SweepClock.now } },
            &st,
        );
        try std.testing.expectEqual(@as(usize, 1), added);
        break :blk sep_base_clk.ticks;
    };
    try std.testing.expect(n_sep >= 4);
    for ([_]Target{ .model_persist, .xlp_persist }) |mode| {
        for (1..n_sep + 1) |tick| {
            var tm = try m.clone(g);
            defer tm.deinit();
            const rows_before = tm.constraints.items.len;
            var clk = SweepClock{ .model_ptr = &m, .x_ptr = lp.x, .target = mode, .trigger_tick = tick };
            defer clk.restore();
            var st = zh.Stats{};
            const added = try zh.separateVerifiedOnOriginal(
                &tm,
                &m,
                &lp,
                8,
                .{ .clock = .{ .context = &clk, .now = SweepClock.now } },
                &st,
            );
            try std.testing.expectEqual(@as(usize, 0), added);
            try std.testing.expectEqual(rows_before, tm.constraints.items.len);
            try std.testing.expect(st.rejected_source >= 1);
            try std.testing.expectEqual(tick, clk.ticks);
        }
    }
}

test "exact_zero_half MILP opt-in collapses odd-cycle nodes, preserves default bit-compatibility, and satisfies 1T==2T parity" {
    var m = try buildMultiOddCycleMilp(g, 4);
    defer m.deinit();

    // Default (exact_zero_half_cuts = false)
    var sol_base = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
    });
    defer sol_base.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_base.status);
    try std.testing.expectEqual(@as(usize, 0), sol_base.exact_zero_half_cuts_stats.admitted);
    try std.testing.expect(milp.feasible(&m, sol_base.x, 0.0, true));

    // Opt-in exact_zero_half_cuts = true (1 thread)
    var sol_zh_1t = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_max_rounds = 2,
        .exact_zero_half_cuts_node_max_depth = 1,
        .use_sparse_dual_reopt = true,
        .threads = 1,
    });
    defer sol_zh_1t.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_zh_1t.status);
    try std.testing.expect(sol_zh_1t.exact_zero_half_cuts_stats.admitted >= 4);
    try std.testing.expect(sol_zh_1t.nodes < sol_base.nodes);
    try std.testing.expect(milp.feasible(&m, sol_zh_1t.x, 0.0, true));
    try std.testing.expectApproxEqAbs(sol_base.objective, sol_zh_1t.objective, 1e-8);

    // 2-thread parity
    var sol_zh_2t = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_max_rounds = 2,
        .exact_zero_half_cuts_node_max_depth = 1,
        .use_sparse_dual_reopt = true,
        .threads = 2,
    });
    defer sol_zh_2t.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_zh_2t.status);
    try std.testing.expect(milp.feasible(&m, sol_zh_2t.x, 0.0, true));
    try std.testing.expectEqual(@as(u64, @bitCast(sol_zh_1t.objective)), @as(u64, @bitCast(sol_zh_2t.objective)));
    try std.testing.expectEqual(sol_zh_1t.nodes, sol_zh_2t.nodes);
    try std.testing.expectEqual(sol_zh_1t.exact_zero_half_cuts_stats.admitted, sol_zh_2t.exact_zero_half_cuts_stats.admitted);
}

test "exact_zero_half exhaustive OOM: deriveSubset, verify, separateVerifiedOnOriginal, and MILP integration" {
    const H = struct {
        fn runDeriveAndSeparate(a: std.mem.Allocator) !void {
            var m = try buildBlossomMatchingModel(a);
            defer m.deinit();
            var lp = try m.solveLp(.{});
            defer lp.deinit();

            const refs = [_]zh.RowRef{
                .{ .row = 0, .sign = .upper },
                .{ .row = 1, .sign = .upper },
                .{ .row = 2, .sign = .upper },
            };
            var proof = try zh.deriveSubset(a, &m, &refs, lp.x, .{}, null);
            defer proof.deinit();
            try std.testing.expect(try proof.verify(&m));

            var target = try m.clone(a);
            defer target.deinit();
            var st = zh.Stats{};
            const added = try zh.separateVerifiedOnOriginal(&target, &m, &lp, 8, .{}, &st);
            try std.testing.expect(added >= 2);
        }

        fn runMilp(a: std.mem.Allocator) !void {
            var m = try buildOddCycleModel(a, 5);
            defer m.deinit();
            var sol = try milp.solve(&m, .{
                .cuts = false,
                .branching = .pseudocost,
                .exact_zero_half_cuts = true,
                .exact_zero_half_cuts_max_rounds = 2,
                .use_sparse_dual_reopt = true,
            });
            defer sol.deinit();
            try std.testing.expectEqual(milp.Status.optimal, sol.status);
            try std.testing.expect(sol.exact_zero_half_cuts_stats.admitted >= 1);
            try std.testing.expect(milp.feasible(&m, sol.x, 0.0, true));
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.runDeriveAndSeparate, .{});
    try std.testing.checkAllAllocationFailures(g, H.runMilp, .{});
}

// Deadlines and source errors are terminal observations, not merely flags checked
// at return: no callback may restore a mutation or run again while unwinding.
test "exact_zero_half deadline tick sweep, live-source batch admission, and whole MILP clock guard" {
    const C = struct {
        ticks: usize = 0,
        stop_tick: usize = 0,
        mutate_tick: usize = 0,
        mp: ?*ex.Model = null,
        xp: ?[]f64 = null,
        saved: f64 = 0,
        dirty: bool = false,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            if (c.ticks == c.mutate_tick) {
                if (c.mp) |m| {
                    c.saved = m.variables.items[0].cost;
                    m.variables.items[0].cost = std.math.nextAfter(f64, c.saved, ex.model.inf);
                } else {
                    c.saved = c.xp.?[0];
                    c.xp.?[0] = std.math.nextAfter(f64, c.saved, ex.model.inf);
                }
                c.dirty = true;
            }
            return if (c.stop_tick != 0 and c.ticks >= c.stop_tick) 1000 else 0;
        }
        fn restore(c: *@This()) void {
            if (!c.dirty) return;
            if (c.mp) |m| m.variables.items[0].cost = c.saved else c.xp.?[0] = c.saved;
            c.dirty = false;
        }
    };
    var m = try buildOddCycleModel(g, 5);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const refs = [_]zh.RowRef{
        .{ .row = 0, .sign = .upper }, .{ .row = 1, .sign = .upper },
        .{ .row = 2, .sign = .upper }, .{ .row = 3, .sign = .upper },
        .{ .row = 4, .sign = .upper },
    };
    // Zero budget is latched on the first tick; a positive budget is swept over
    // each subsequent derivation tick, including the last verification tick.
    for (1..5) |tick| {
        var c = C{ .stop_tick = tick };
        var st = zh.Stats{};
        try std.testing.expectError(error.TimeLimit, zh.deriveSubset(g, &m, &refs, lp.x, .{
            .clock = .{ .context = &c, .now = C.now },
            .max_time_ns = if (tick == 1) 0 else 100,
        }, &st));
        try std.testing.expectEqual(tick, c.ticks);
        try std.testing.expectEqual(@as(usize, 1), st.stopped_budget);
        try std.testing.expectEqual(@as(usize, 0), st.compiled);
    }
    var base = C{};
    const sep_ticks = blk: {
        var tm = try m.clone(g);
        defer tm.deinit();
        var st = zh.Stats{};
        try std.testing.expectEqual(@as(usize, 1), try zh.separateVerifiedOnOriginal(&tm, &m, &lp, 8, .{
            .clock = .{ .context = &base, .now = C.now },
            .max_time_ns = 100,
        }, &st));
        break :blk base.ticks;
    };
    for (1..sep_ticks + 1) |tick| {
        var tm = try m.clone(g);
        defer tm.deinit();
        const before = tm.constraints.items.len;
        var c = C{ .stop_tick = tick };
        var st = zh.Stats{};
        try std.testing.expectEqual(@as(usize, 0), try zh.separateVerifiedOnOriginal(&tm, &m, &lp, 8, .{
            .clock = .{ .context = &c, .now = C.now },
            .max_time_ns = if (tick == 1) 0 else 100,
        }, &st));
        try std.testing.expectEqual(tick, c.ticks);
        try std.testing.expectEqual(before, tm.constraints.items.len);
        try std.testing.expect(st.stopped_budget > 0);
    }
    // Sweep 1-ULP mutations on original, target, lp.source, and lp.x. The last
    // callback occurs AFTER capacity reservation and must still roll back all rows.
    for (0..4) |which| {
        for (1..sep_ticks + 1) |tick| {
            var tm = try m.clone(g);
            defer tm.deinit();
            var c = C{ .mutate_tick = tick };
            c.mp = switch (which) {
                0 => &m,
                1 => &tm,
                2 => &lp.source,
                else => null,
            };
            if (which == 3) c.xp = lp.x;
            defer c.restore();
            var st = zh.Stats{};
            const before = tm.constraints.items.len;
            try std.testing.expectEqual(@as(usize, 0), try zh.separateVerifiedOnOriginal(&tm, &m, &lp, 8, .{
                .clock = .{ .context = &c, .now = C.now },
                .max_time_ns = 100,
            }, &st));
            try std.testing.expectEqual(tick, c.ticks);
            try std.testing.expectEqual(before, tm.constraints.items.len);
            try std.testing.expect(st.rejected_source > 0);
        }
    }
    var milp_base = C{};
    const milp_ticks = blk: {
        var sol = try milp.solve(&m, .{
            .cuts = false,
            .exact_zero_half_cuts = true,
            .use_sparse_dual_reopt = true,
            .exact_zero_half_cuts_options = .{ .clock = .{ .context = &milp_base, .now = C.now } },
        });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.optimal, sol.status);
        break :blk milp_base.ticks;
    };
    for (1..milp_ticks + 1) |tick| {
        var c = C{ .mutate_tick = tick, .mp = &m };
        defer c.restore();
        try std.testing.expectError(error.SourceMutated, milp.solve(&m, .{
            .cuts = false,
            .exact_zero_half_cuts = true,
            .use_sparse_dual_reopt = true,
            .exact_zero_half_cuts_options = .{ .clock = .{ .context = &c, .now = C.now } },
        }));
        try std.testing.expectEqual(tick, c.ticks);
    }
    // Scheduling-time expiry (outside separate) also freezes the observer.
    var budget = C{ .stop_tick = 1 };
    var sol = try milp.solve(&m, .{
        .cuts = false,
        .exact_zero_half_cuts = true,
        .use_sparse_dual_reopt = true,
        .exact_zero_half_cuts_options = .{ .clock = .{ .context = &budget, .now = C.now }, .max_time_ns = 0 },
    });
    defer sol.deinit();
    try std.testing.expectEqual(@as(usize, 1), budget.ticks);
    try std.testing.expectEqual(@as(usize, 0), sol.exact_zero_half_cuts_stats.admitted);
    try std.testing.expect(milp.feasible(&m, sol.x, 0.0, true));
}

test "exact_zero_half zero RHS/coefficient gcd and checked i128 overflow fail closed" {
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..65) |_| _ = try m.addInteger(-1.0, 2.0, 0.0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 0 } }, -ex.model.inf, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 0 }}, -ex.model.inf, 1);
    var x: [65]f64 = @splat(0);
    x[0] = 0.5;
    var p = try zh.deriveSubset(g, &m, &.{.{ .row = 0, .sign = .upper }}, &x, .{}, null);
    defer p.deinit();
    try std.testing.expectEqual(@as(i128, 0), p.int_rhs);
    try std.testing.expectEqual(@as(i128, 1), p.norm_gcd);
    try std.testing.expect(try p.verify(&m));
    try std.testing.expectError(error.ZeroCut, zh.deriveSubset(g, &m, &.{.{ .row = 1, .sign = .upper }}, &x, .{}, null));
    const saved = p.norm_gcd;
    for ([_]i128{ 0, -1, std.math.minInt(i128), std.math.maxInt(i128) }) |bad| {
        p.norm_gcd = bad;
        try std.testing.expect(!(try p.verify(&m)));
    }
    p.norm_gcd = saved;
    const big = std.math.ldexp(@as(f64, 1), 126);
    for (0..3) |_| _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = big }}, -ex.model.inf, 1);
    try std.testing.expectError(error.Overflow, zh.deriveSubset(g, &m, &.{
        .{ .row = 2, .sign = .upper }, .{ .row = 3, .sign = .upper }, .{ .row = 4, .sign = .upper },
    }, &x, .{}, null));
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = std.math.ldexp(@as(f64, 1), -127) }}, -ex.model.inf, 1);
    if (zh.deriveSubset(g, &m, &.{.{ .row = 5, .sign = .upper }}, &x, .{}, null)) |value| {
        var unexpected = value;
        unexpected.deinit();
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err == error.Overflow or err == error.UnrepresentableDyadic);
    }
}

test "exact_zero_half exhaustive OOM on n=65 two-word GF(2), derivation and verification heap paths" {
    var m = try buildOddCycleModel(g, 65);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var refs: [65]zh.RowRef = undefined;
    for (&refs, 0..) |*r, i| r.* = .{ .row = i, .sign = .upper };
    const H = struct {
        fn run(a: std.mem.Allocator, source: *const ex.Model, point: *const ex.model.LpSolution, rows: []const zh.RowRef) !void {
            var p = try zh.deriveSubset(a, source, rows, point.x, .{}, null);
            defer p.deinit();
            try std.testing.expect(try p.verify(source));
            var target = try source.clone(a);
            defer target.deinit();
            var st = zh.Stats{};
            try std.testing.expectEqual(@as(usize, 1), try zh.separateVerifiedOnOriginal(&target, source, point, 1, .{
                .max_candidate_rows = 128,
                .max_rows_in_cut = 65,
            }, &st));
        }
    };
    try std.testing.checkAllAllocationFailures(g, H.run, .{ &m, &lp, @as([]const zh.RowRef, &refs) });
}

test "exact_zero_half catches LP status mutation and x slice rebinding on every batch callback" {
    var m = try buildOddCycleModel(g, 5);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const C = struct {
        lp: *ex.model.LpSolution,
        trigger: usize = 0,
        ticks: usize = 0,
        rebind: bool = false,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            if (c.ticks == c.trigger) {
                if (c.rebind) c.lp.x = c.lp.x[0 .. c.lp.x.len - 1] else c.lp.status = .iteration_limit;
            }
            return @intCast(c.ticks);
        }
    };
    var base = C{ .lp = &lp };
    {
        var target = try m.clone(g);
        defer target.deinit();
        var st = zh.Stats{};
        try std.testing.expectEqual(@as(usize, 1), try zh.separateVerifiedOnOriginal(&target, &m, &lp, 8, .{
            .clock = .{ .context = &base, .now = C.now },
        }, &st));
    }
    for ([_]bool{ false, true }) |rebind| {
        for (1..base.ticks + 1) |tick| {
            var target = try m.clone(g);
            defer target.deinit();
            const x = lp.x;
            defer {
                lp.x = x;
                lp.status = .optimal;
            }
            var c = C{ .lp = &lp, .trigger = tick, .rebind = rebind };
            var st = zh.Stats{};
            const nrows = target.constraints.items.len;
            try std.testing.expectEqual(@as(usize, 0), try zh.separateVerifiedOnOriginal(&target, &m, &lp, 8, .{
                .clock = .{ .context = &c, .now = C.now },
            }, &st));
            try std.testing.expectEqual(tick, c.ticks);
            try std.testing.expectEqual(nrows, target.constraints.items.len);
            try std.testing.expect(st.rejected_source > 0);
        }
    }
}

test "exact_zero_half passive and generous clock preserves all valid cuts across ignorable candidate skips" {
    const StepClock = struct {
        ticks: usize = 0,
        step_ns: i128 = 10,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            return @as(i128, @intCast(self.ticks)) * self.step_ns;
        }
    };
    var m = ex.Model.init(g);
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

    var m_noclk = try m.clone(g);
    defer m_noclk.deinit();
    var lp_noclk = try m_noclk.solveLp(.{});
    defer lp_noclk.deinit();
    var st_noclk = zh.Stats{};
    const cuts_noclk = try zh.separate(&m_noclk, &lp_noclk, 8, .{}, &st_noclk);
    try std.testing.expectEqual(@as(usize, 4), cuts_noclk);

    var m_clk = try m.clone(g);
    defer m_clk.deinit();
    var lp_clk = try m_clk.solveLp(.{});
    defer lp_clk.deinit();
    var pclk = StepClock{ .step_ns = 10 };
    var st_clk = zh.Stats{};
    const cuts_clk = try zh.separate(&m_clk, &lp_clk, 8, .{
        .clock = .{ .context = &pclk, .now = StepClock.now },
        .max_time_ns = null,
    }, &st_clk);
    try std.testing.expectEqual(cuts_noclk, cuts_clk);
    try std.testing.expectEqual(@as(usize, 0), st_clk.stopped_budget);
}
