const std = @import("std");
const ex = @import("root.zig");
const aggr = ex.exact_aggr_cuts;
const mir = ex.exact_mir;
const milp = ex.milp;
const R = aggr.R;
const g = std.testing.allocator;

/// Builds a 2-row continuous-linking MILP where 1-row MIR emits ZERO cuts at the LP optimum
/// `(x1 = 2, x2 = 0.5, s = 1)`, while exact 2-row aggregation `1*row0 + 1*row1` cancels `s`
/// to `2 x1 + 2 x2 <= 5` -> exact c-MIR cut `x1 + x2 <= 2`!
fn buildCancelContinuousModel(a: std.mem.Allocator) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    _ = try m.addInteger(0.0, 2.0, -2.0); // x0
    _ = try m.addInteger(0.0, 2.0, -1.0); // x1
    _ = try m.addVar(0.0, 10.0, 0.0); // s >= 0 continuous
    // Row 0: 2*x0 - s <= 3
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = -1.0 },
    }, -ex.model.inf, 3.0);
    // Row 1: 2*x1 + s <= 2
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);
    owned = false;
    return m;
}

/// Builds a 2-row model where `s` is a FREE continuous variable `(-inf, +inf)`:
/// 1-row MIR MUST fail closed on both rows (`error.UnboundedVariable`), while exact
/// 2-row aggregation `(mult_1 = 2, mult_2 = 1)` cancels `s` identically (`-6s + 6s = 0`)
/// to `4 x0 + 4 x1 <= 10` -> `x0 + x1 <= 2`!
fn buildFreeContinuousCancelModel(a: std.mem.Allocator) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    _ = try m.addInteger(0.0, 3.0, -2.0); // x0
    _ = try m.addInteger(0.0, 3.0, -1.0); // x1
    _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.0); // free s!
    // Row 0: 2*x0 - 3*s <= 3
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = -3.0 },
    }, -ex.model.inf, 3.0);
    // Row 1: 4*x1 + 6*s <= 4
    _ = try m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 4.0 },
        .{ .variable = 2, .coefficient = 6.0 },
    }, -ex.model.inf, 4.0);
    owned = false;
    return m;
}

/// Multi-block coupled continuous-linking MILP where 2-row aggregation cancels continuous
/// linking slacks across every block to tighten the root relaxation and prune B&B nodes.
fn buildMultiBlockCancelMilp(a: std.mem.Allocator, blocks: usize) !ex.Model {
    var m = ex.Model.init(a);
    var owned = true;
    errdefer if (owned) m.deinit();
    // Per block: 2 integer vars in [0, 3], 1 continuous linking slack s_b in [0, 6].
    for (0..blocks) |b| {
        const c0 = -@as(f64, @floatFromInt((b * 5 + 3) % 7 + 3)) / 2.0;
        const c1 = -@as(f64, @floatFromInt((b * 3 + 2) % 5 + 1)) / 2.0;
        _ = try m.addInteger(0.0, 3.0, c0);
        _ = try m.addInteger(0.0, 3.0, c1);
        _ = try m.addVar(0.0, 6.0, 0.0);
    }
    for (0..blocks) |b| {
        const base = b * 3;
        // 2*x0 - s <= 3, 2*x1 + s <= 2 => sum: 2*x0 + 2*x1 <= 5 => x0 + x1 <= 2
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = -1.0 },
        }, -ex.model.inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);
    }
    // Global budget linking all blocks.
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(a);
    for (0..blocks) |b| {
        try terms.append(a, .{ .variable = b * 3 + 0, .coefficient = 1.0 });
        try terms.append(a, .{ .variable = b * 3 + 1, .coefficient = 1.0 });
    }
    _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(blocks)) * 1.75);
    owned = false;
    return m;
}

test "exact_aggr_cuts cancels continuous slack where 1-row MIR emits 0 cuts and closes root gap" {
    var m = try buildCancelContinuousModel(g);
    defer m.deinit();

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    try std.testing.expectEqual(ex.simplex.Status.optimal, lp.status);
    try std.testing.expectApproxEqAbs(@as(f64, -4.5), lp.objective, 1e-8);

    // Confirm 1-row exact MIR finds ZERO cuts at LP optimum (2, 0.5, 1).
    var mir_m = try m.clone(g);
    defer mir_m.deinit();
    var mir_st = mir.Stats{};
    const mir_added = try mir.separate(&mir_m, &lp, 8, .{}, &mir_st);
    try std.testing.expectEqual(@as(usize, 0), mir_added);

    // Confirm 2-row exact aggregated MIR cancels continuous `s` and produces valid cut `x0 + x1 <= 2`.
    var proof = try aggr.derivePair(g, &m, 0, .upper, 1, .upper, 1, 1, 2, lp.x, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(@as(?usize, 2), proof.canceled_var);
    try std.testing.expectEqual(aggr.BoundShift.none, proof.shifts[2]);
    try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[0]);
    try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[1]);
    try std.testing.expectEqual(@as(i128, 0), proof.int_coeffs[2]);
    try std.testing.expectEqual(@as(i128, 2), proof.int_rhs);

    var aggr_st = aggr.Stats{};
    const added = try aggr.separate(&m, &lp, 8, .{}, &aggr_st);
    try std.testing.expectEqual(@as(usize, 1), added);
    try std.testing.expectEqual(@as(usize, 1), aggr_st.admitted);

    var lp2 = try m.solveLp(.{});
    defer lp2.deinit();
    try std.testing.expectEqual(ex.simplex.Status.optimal, lp2.status);
    try std.testing.expectApproxEqAbs(@as(f64, -4.0), lp2.objective, 1e-8);
    try std.testing.expect(milp.feasible(&m, lp2.x, 0.0, true));
}

test "exact_aggr_cuts cancels FREE continuous variable with non-unit multipliers (2, 1) and handles Tier-3 (1, 1) shared-integer rows" {
    // 1. Free continuous variable cancellation: 2*(2x0 - 3s <= 3) + 1*(4x1 + 6s <= 4) => 4x0 + 4x1 <= 10 => x0 + x1 <= 2.
    {
        var m = try buildFreeContinuousCancelModel(g);
        defer m.deinit();
        var lp = try m.solveLp(.{});
        defer lp.deinit();
        try std.testing.expectEqual(ex.simplex.Status.optimal, lp.status);

        // 1-row MIR cannot separate either row because s is free (-inf, +inf).
        var mir_m = try m.clone(g);
        defer mir_m.deinit();
        var mir_st = mir.Stats{};
        try std.testing.expectEqual(@as(usize, 0), try mir.separate(&mir_m, &lp, 8, .{}, &mir_st));

        var st = aggr.Stats{};
        const added = try aggr.separate(&m, &lp, 8, .{}, &st);
        try std.testing.expectEqual(@as(usize, 1), added);
        try std.testing.expect(st.cancel_pairs_tried >= 1);

        var lp2 = try m.solveLp(.{});
        defer lp2.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -4.0), lp2.objective, 1e-8);
    }

    // 2. Tier-3 unit (1, 1) shared-integer aggregation:
    //    Row 0: 2*x0 + x1 <= 3, Row 1: x1 + 2*x2 <= 2, x0, x1, x2 in Z_>=0.
    //    At x_lp = (0.75, 1.5, 0.25): sum is 2*x0 + 2*x1 + 2*x2 <= 5 => x0 + x1 + x2 <= 2 (violated by 0.5!).
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addInteger(0.0, 4.0, -1.0);
        _ = try m.addInteger(0.0, 4.0, -1.0);
        _ = try m.addInteger(0.0, 4.0, -1.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 2.0 },
            .{ .variable = 1, .coefficient = 1.0 },
        }, -ex.model.inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = 1, .coefficient = 1.0 },
            .{ .variable = 2, .coefficient = 2.0 },
        }, -ex.model.inf, 2.0);
        const x_lp = [_]f64{ 0.75, 1.5, 0.25 };
        var proof = try aggr.derivePair(g, &m, 0, .upper, 1, .upper, 1, 1, null, &x_lp, .{}, null);
        defer proof.deinit();
        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[0]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[1]);
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[2]);
        try std.testing.expectEqual(@as(i128, 2), proof.int_rhs);
    }
}

test "exact_aggr_cuts rejects every adversarial proof forgery, -0.0 mutation, and transient Clock mutation" {
    var m = try buildCancelContinuousModel(g);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();

    var proof = try aggr.derivePair(g, &m, 0, .upper, 1, .upper, 1, 1, 2, lp.x, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // 1. row_1 == row_2
    {
        const saved = proof.row_2;
        proof.row_2 = proof.row_1;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.row_2 = saved;
    }
    // 2. Non-positive multiplier
    {
        const saved = proof.mult_1;
        proof.mult_1 = 0;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.mult_1 = -1;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.mult_1 = saved;
    }
    // 3. Non-primitive multipliers gcd(2, 2) != 1
    {
        proof.mult_1 = 2;
        proof.mult_2 = 2;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.mult_1 = 1;
        proof.mult_2 = 1;
    }
    // 4. Forged canceled_var pointing to non-canceled variable
    {
        proof.canceled_var = 0;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.canceled_var = 99;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.canceled_var = 2;
    }
    // 5. Forged sign_1
    {
        proof.sign_1 = .lower;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.sign_1 = .upper;
    }
    // 6. Forged shift on canceled variable / active variable
    {
        proof.shifts[2] = .lower;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.shifts[2] = .none;

        const saved_sh = proof.shifts[0];
        proof.shifts[0] = if (saved_sh == .upper) .lower else .upper;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.shifts[0] = saved_sh;
    }
    // 7. Forged divisor, mir_rhs, int_rhs, rhs, dropped term
    {
        const saved_div = proof.divisor;
        proof.divisor = R.init(-2, 1) catch unreachable;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.divisor = saved_div;

        proof.int_rhs -= 1;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.int_rhs += 1;

        proof.rhs -= 0.5;
        try std.testing.expect(!(try proof.verify(&m)));
        proof.rhs += 0.5;

        const saved_terms = proof.terms;
        proof.terms = saved_terms[0 .. saved_terms.len - 1];
        try std.testing.expect(!(try proof.verify(&m)));
        proof.terms = saved_terms;
    }
    // 8. Bit-exact -0.0 mutation on model
    {
        const saved_off = m.objective_offset;
        m.objective_offset = -0.0;
        try std.testing.expect(!(try proof.verify(&m)));
        m.objective_offset = saved_off;
    }
    try std.testing.expect(try proof.verify(&m));

    // 9. Sticky Clock transient mutation (mutates & restores m inside Clock.now!)
    const TamperCtx = struct {
        model_ptr: *ex.Model,
        ticks: i128 = 0,
        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.ticks == 2) {
                const old = self.model_ptr.constraints.items[0].upper;
                self.model_ptr.constraints.items[0].upper = old + 1.0;
            } else if (self.ticks == 3) {
                self.model_ptr.constraints.items[0].upper -= 1.0;
            }
            return self.ticks * 1000;
        }
    };
    var tctx = TamperCtx{ .model_ptr = &m };
    const tamper_clk = aggr.Clock{ .context = &tctx, .now = TamperCtx.now };
    try std.testing.expectError(
        error.SourceMutated,
        aggr.derivePair(g, &m, 0, .upper, 1, .upper, 1, 1, 2, lp.x, .{ .clock = tamper_clk }, null),
    );
    tctx.ticks = 0;
    const rows_before = m.constraints.items.len;
    var st_t = aggr.Stats{};
    const admitted_t = try aggr.separate(&m, &lp, 8, .{ .clock = tamper_clk }, &st_t);
    try std.testing.expectEqual(@as(usize, 0), admitted_t);
    try std.testing.expectEqual(rows_before, m.constraints.items.len);
    try std.testing.expect(st_t.rejected_source >= 1);
}

test "exact_aggr_cuts exhaustive Clock tick-sweep with stats!=null rejects every tick on m and x_lp with zero post-check ticks" {
    const Target = enum { none, model_persist, model_transient, xlp_persist, xlp_transient };
    const SweepClock = struct {
        model_ptr: ?*ex.Model = null,
        x_ptr: ?[]f64 = null,
        target: Target = .none,
        trigger_tick: usize = 0,
        ticks: usize = 0,
        mutated_applied: bool = false,
        saved_f64: f64 = 0.0,

        fn restore(self: *@This()) void {
            if (!self.mutated_applied) return;
            switch (self.target) {
                .model_persist, .model_transient => {
                    if (self.model_ptr) |mp| mp.constraints.items[0].upper = self.saved_f64;
                },
                .xlp_persist, .xlp_transient => {
                    if (self.x_ptr) |xp| xp[0] = self.saved_f64;
                },
                .none => {},
            }
            self.mutated_applied = false;
        }

        fn now(ctx: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ticks += 1;
            if (self.target != .none and self.ticks == self.trigger_tick) {
                switch (self.target) {
                    .model_persist, .model_transient => {
                        const mp = self.model_ptr.?;
                        self.saved_f64 = mp.constraints.items[0].upper;
                        mp.constraints.items[0].upper = self.saved_f64 + 1.0;
                        self.mutated_applied = true;
                    },
                    .xlp_persist, .xlp_transient => {
                        const xp = self.x_ptr.?;
                        self.saved_f64 = xp[0];
                        xp[0] = self.saved_f64 + 0.25;
                        self.mutated_applied = true;
                    },
                    .none => {},
                }
            } else if (self.mutated_applied and (self.target == .model_transient or self.target == .xlp_transient) and self.ticks == self.trigger_tick + 1) {
                self.restore();
            }
            return @as(i128, @intCast(self.ticks)) * 10;
        }
    };

    var m = try buildCancelContinuousModel(g);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();

    // 1. Baseline unmutated derivePair with stats != null: measure exact tick count N and
    //    verify non-overlapping derive_ns == 10ns and verify_ns == 10ns (no double-counting!).
    var base_clk = SweepClock{};
    var st_base = aggr.Stats{};
    {
        var p = try aggr.derivePair(
            g,
            &m,
            0,
            .upper,
            1,
            .upper,
            1,
            1,
            2,
            lp.x,
            .{ .clock = .{ .context = &base_clk, .now = SweepClock.now } },
            &st_base,
        );
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
    }
    const n_ticks = base_clk.ticks;
    try std.testing.expectEqual(@as(usize, 4), n_ticks);
    try std.testing.expectEqual(@as(u64, 10), st_base.derive_ns);
    try std.testing.expectEqual(@as(u64, 10), st_base.verify_ns);

    // 2. Exhaustive tick-sweep across EVERY tick 1..N on derivePair(stats != null) for all 4 mutation modes.
    const modes = [_]Target{ .model_persist, .model_transient, .xlp_persist, .xlp_transient };
    for (modes) |mode| {
        for (1..n_ticks + 1) |tick| {
            var clk = SweepClock{
                .model_ptr = &m,
                .x_ptr = lp.x,
                .target = mode,
                .trigger_tick = tick,
            };
            defer clk.restore();
            var st = aggr.Stats{};
            const res = aggr.derivePair(
                g,
                &m,
                0,
                .upper,
                1,
                .upper,
                1,
                1,
                2,
                lp.x,
                .{ .clock = .{ .context = &clk, .now = SweepClock.now } },
                &st,
            );
            try std.testing.expectError(error.SourceMutated, res);
            try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
            // Zero post-check Clock.now ticks may ever fire beyond baseline n_ticks!
            try std.testing.expect(clk.ticks <= n_ticks);
        }
    }

    // 3. Overshoot check: trigger on tick N + 1 must NEVER fire (proves zero post-check ticks).
    {
        var clk = SweepClock{
            .model_ptr = &m,
            .x_ptr = lp.x,
            .target = .model_persist,
            .trigger_tick = n_ticks + 1,
        };
        defer clk.restore();
        var st = aggr.Stats{};
        var p = try aggr.derivePair(
            g,
            &m,
            0,
            .upper,
            1,
            .upper,
            1,
            1,
            2,
            lp.x,
            .{ .clock = .{ .context = &clk, .now = SweepClock.now } },
            &st,
        );
        defer p.deinit();
        try std.testing.expectEqual(n_ticks, clk.ticks);
        try std.testing.expect(!clk.mutated_applied);
        try std.testing.expect(p.matches(&m));
        try std.testing.expect(try p.verify(&m));
    }

    // 4. Error-path (NoViolation) tick-sweep with stats != null at an integer-feasible point x_int = (1, 1, 0).
    var x_int = [_]f64{ 1.0, 1.0, 0.0 };
    var err_base_clk = SweepClock{};
    var st_err_base = aggr.Stats{};
    try std.testing.expectError(
        error.IntegerRhs,
        aggr.derivePair(
            g,
            &m,
            0,
            .upper,
            1,
            .upper,
            1,
            1,
            2,
            &x_int,
            .{ .clock = .{ .context = &err_base_clk, .now = SweepClock.now } },
            &st_err_base,
        ),
    );
    const n_err_ticks = err_base_clk.ticks;
    try std.testing.expectEqual(@as(usize, 2), n_err_ticks);
    try std.testing.expectEqual(@as(u64, 10), st_err_base.derive_ns);
    for ([_]Target{ .model_persist, .xlp_persist }) |mode| {
        for (1..n_err_ticks + 1) |tick| {
            var clk = SweepClock{
                .model_ptr = &m,
                .x_ptr = &x_int,
                .target = mode,
                .trigger_tick = tick,
            };
            defer clk.restore();
            var st = aggr.Stats{};
            try std.testing.expectError(
                error.SourceMutated,
                aggr.derivePair(
                    g,
                    &m,
                    0,
                    .upper,
                    1,
                    .upper,
                    1,
                    1,
                    2,
                    &x_int,
                    .{ .clock = .{ .context = &clk, .now = SweepClock.now } },
                    &st,
                ),
            );
            try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
            try std.testing.expect(clk.ticks <= n_err_ticks);
        }
    }

    // 5. Exhaustive tick-sweep on separateVerifiedOnOriginal across every tick 1..N_sep.
    var sep_base_clk = SweepClock{};
    const n_sep_ticks = blk: {
        var t_m = try m.clone(g);
        defer t_m.deinit();
        var st_s = aggr.Stats{};
        const added = try aggr.separateVerifiedOnOriginal(
            &t_m,
            &m,
            &lp,
            8,
            .{ .clock = .{ .context = &sep_base_clk, .now = SweepClock.now } },
            &st_s,
        );
        try std.testing.expectEqual(@as(usize, 1), added);
        break :blk sep_base_clk.ticks;
    };
    try std.testing.expect(n_sep_ticks >= 4);
    for ([_]Target{ .model_persist, .xlp_persist }) |mode| {
        for (1..n_sep_ticks + 1) |tick| {
            var t_m = try m.clone(g);
            defer t_m.deinit();
            const rows_b = t_m.constraints.items.len;
            var clk = SweepClock{
                .model_ptr = &m,
                .x_ptr = lp.x,
                .target = mode,
                .trigger_tick = tick,
            };
            defer clk.restore();
            var st = aggr.Stats{};
            const added = try aggr.separateVerifiedOnOriginal(
                &t_m,
                &m,
                &lp,
                8,
                .{ .clock = .{ .context = &clk, .now = SweepClock.now } },
                &st,
            );
            try std.testing.expectEqual(@as(usize, 0), added);
            try std.testing.expectEqual(rows_b, t_m.constraints.items.len);
            try std.testing.expect(st.rejected_source >= 1);
            try std.testing.expect(clk.ticks <= n_sep_ticks);
        }
    }
}

test "exact_aggr_cuts MILP opt-in reduces nodes, preserves default bit-compatibility, and satisfies 1T==2T parity" {
    var m = try buildMultiBlockCancelMilp(g, 5);
    defer m.deinit();

    // Baseline without exact_aggr_cuts (default false).
    var sol_base = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
    });
    defer sol_base.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_base.status);
    try std.testing.expectEqual(@as(usize, 0), sol_base.exact_aggr_cuts_stats.admitted);
    try std.testing.expect(milp.feasible(&m, sol_base.x, 0.0, true));

    // Opt-in exact_aggr_cuts = true (threads = 1).
    var sol_aggr_1t = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_aggr_cuts = true,
        .exact_aggr_cuts_max_rounds = 2,
        .exact_aggr_cuts_node_max_depth = 1,
        .use_sparse_dual_reopt = true,
        .threads = 1,
    });
    defer sol_aggr_1t.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_aggr_1t.status);
    try std.testing.expect(sol_aggr_1t.exact_aggr_cuts_stats.admitted >= 1);
    try std.testing.expect(sol_aggr_1t.nodes <= sol_base.nodes);
    try std.testing.expect(milp.feasible(&m, sol_aggr_1t.x, 0.0, true));
    try std.testing.expectApproxEqAbs(sol_base.objective, sol_aggr_1t.objective, 1e-8);

    // 2-thread parity check.
    var sol_aggr_2t = try milp.solve(&m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_aggr_cuts = true,
        .exact_aggr_cuts_max_rounds = 2,
        .exact_aggr_cuts_node_max_depth = 1,
        .use_sparse_dual_reopt = true,
        .threads = 2,
    });
    defer sol_aggr_2t.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol_aggr_2t.status);
    try std.testing.expect(milp.feasible(&m, sol_aggr_2t.x, 0.0, true));
    try std.testing.expectApproxEqAbs(sol_aggr_1t.objective, sol_aggr_2t.objective, 1e-8);
}

test "exact_aggr_cuts fail-closed guards: quadratic rejection, max_coeff_mag, clock budget, and structural presolve combo" {
    // 1. Quadratic model rejected cleanly.
    {
        var qm = try buildCancelContinuousModel(g);
        defer qm.deinit();
        try qm.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 1.0 }});
        const x_lp = [_]f64{ 2.0, 0.5, 1.0 };
        try std.testing.expectError(
            error.NotLinear,
            aggr.derivePair(g, &qm, 0, .upper, 1, .upper, 1, 1, 2, &x_lp, .{}, null),
        );
    }

    // 2. max_coeff_mag skips oversized primitive cuts rather than dropping terms.
    {
        var m = try buildCancelContinuousModel(g);
        defer m.deinit();
        var lp = try m.solveLp(.{});
        defer lp.deinit();
        // Cut is x0 + x1 <= 2 (rhs mag 2): cap = 1 must reject cleanly with InexactConversion.
        try std.testing.expectError(
            error.InexactConversion,
            aggr.derivePair(g, &m, 0, .upper, 1, .upper, 1, 1, 2, lp.x, .{ .max_coeff_mag = 1 }, null),
        );
    }

    // 3. Zero-ns clock budget stops cleanly with stopped_budget >= 1 and 0 cuts admitted.
    {
        const FakeClk = struct {
            t: i128 = 0,
            fn now(ctx: *anyopaque) i128 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.t += 100;
                return self.t;
            }
        };
        var m = try buildCancelContinuousModel(g);
        defer m.deinit();
        var lp = try m.solveLp(.{});
        defer lp.deinit();
        var fc = FakeClk{};
        var st = aggr.Stats{};
        const added = try aggr.separate(&m, &lp, 8, .{
            .clock = .{ .context = &fc, .now = FakeClk.now },
            .max_time_ns = 0,
        }, &st);
        try std.testing.expectEqual(@as(usize, 0), added);
        try std.testing.expect(st.stopped_budget >= 1);
    }

    // 4. Combined exact_aggr_cuts + exact_structural_presolve + use_sparse_dual_reopt.
    {
        var m = try buildMultiBlockCancelMilp(g, 3);
        defer m.deinit();
        var sol = try milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .exact_structural_presolve = true,
            .exact_aggr_cuts = true,
            .use_sparse_dual_reopt = true,
        });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.optimal, sol.status);
        try std.testing.expect(milp.feasible(&m, sol.x, 0.0, true));
    }
}

test "exact_aggr_cuts exhaustive OOM: derivePair, verify, separateVerifiedOnOriginal, and opt-in MILP (0 leaks)" {
    const H = struct {
        fn runDirect(a: std.mem.Allocator) !void {
            var orig = try buildCancelContinuousModel(a);
            defer orig.deinit();
            var target = try orig.clone(a);
            defer target.deinit();
            var lp = try target.solveLp(.{});
            defer lp.deinit();

            var proof = try aggr.derivePair(a, &orig, 0, .upper, 1, .upper, 1, 1, 2, lp.x, .{}, null);
            defer proof.deinit();
            try std.testing.expect(try proof.verify(&orig));

            var st = aggr.Stats{};
            const added = try aggr.separateVerifiedOnOriginal(&target, &orig, &lp, 4, .{}, &st);
            try std.testing.expectEqual(@as(usize, 1), added);
        }

        fn runMilp(a: std.mem.Allocator) !void {
            var m = try buildCancelContinuousModel(a);
            defer m.deinit();
            var sol = try milp.solve(&m, .{
                .cuts = false,
                .branching = .pseudocost,
                .exact_aggr_cuts = true,
                .exact_aggr_cuts_max_rounds = 1,
                .exact_aggr_cuts_node_max_depth = 1,
                .use_sparse_dual_reopt = true,
            });
            defer sol.deinit();
            try std.testing.expectEqual(milp.Status.optimal, sol.status);
            try std.testing.expectEqual(@as(usize, 1), sol.exact_aggr_cuts_stats.admitted);
            try std.testing.expect(milp.feasible(&m, sol.x, 0.0, true));
        }
    };
    try H.runDirect(g);
    try std.testing.checkAllAllocationFailures(g, H.runDirect, .{});
    try H.runMilp(g);
    try std.testing.checkAllAllocationFailures(g, H.runMilp, .{});
}
