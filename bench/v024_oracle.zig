//! Emitter for bench/fraction_v024.py.
//! Zero mathematical oracle logic lives here: it executes public `extremum.dual_simplex`,
//! `extremum.exact_presolve`, and `extremum.milp` APIs and emits binary64 bitstrings and
//! basis indices for independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v024");
const A = std.mem.Allocator;
const W = std.Io.Writer;

fn bitField(out: *W, key: []const u8, v: f64) !void {
    try out.print(",\"{s}\":\"{x:0>16}\"", .{ key, @as(u64, @bitCast(v)) });
}

fn vec(out: *W, values: []const f64) !void {
    try out.writeByte('[');
    for (values, 0..) |v, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("\"{x:0>16}\"", .{@as(u64, @bitCast(v))});
    }
    try out.writeByte(']');
}

fn vecField(out: *W, key: []const u8, values: []const f64) !void {
    try out.print(",\"{s}\":", .{key});
    try vec(out, values);
}

fn usizeVecField(out: *W, key: []const u8, values: []const usize) !void {
    try out.print(",\"{s}\":[", .{key});
    for (values, 0..) |v, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("{d}", .{v});
    }
    try out.writeByte(']');
}

fn statusVecField(out: *W, key: []const u8, values: []const ex.dual_simplex.VarStatus) !void {
    try out.print(",\"{s}\":[", .{key});
    for (values, 0..) |v, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("\"{s}\"", .{@tagName(v)});
    }
    try out.writeByte(']');
}

fn buildModel(g: A, vars: []const corpus.VarSpec, rows: []const corpus.RowSpec, maximize: bool, offset: f64) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    m.objective_sense = if (maximize) .maximize else .minimize;
    m.objective_offset = offset;
    for (vars) |v| {
        switch (v.kind) {
            0 => _ = try m.addVar(v.lo, v.hi, v.cost),
            1 => _ = try m.addBinary(v.cost),
            else => _ = try m.addInteger(v.lo, v.hi, v.cost),
        }
    }
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(g);
    for (rows) |r| {
        terms.clearRetainingCapacity();
        for (r.terms) |t| try terms.append(g, .{ .variable = t.j, .coefficient = t.a });
        _ = try m.addConstraint(terms.items, r.lo, r.hi);
    }
    m_owned = false;
    return m;
}

const ForgeryCounts = struct { tested: usize, rejected: usize };
fn runForgeries(g: A, m: *const ex.Model, sol: *ex.dual_simplex.Solution, tol: f64) !ForgeryCounts {
    var tested: usize = 0;
    var rejected: usize = 0;
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;

    // 1. Objective perturbation forgery (if optimal)
    if (sol.status == .optimal) {
        const orig_obj = sol.objective;
        sol.objective = orig_obj + 0.25;
        tested += 1;
        if (!(try sol.verify(m, vtol))) rejected += 1;
        sol.objective = orig_obj;

        // 2. Primal perturbation forgery
        if (sol.lp.x.len > 0) {
            const orig_x0 = sol.lp.x[0];
            sol.lp.x[0] = orig_x0 + 1.0;
            tested += 1;
            if (!(try sol.verify(m, vtol))) rejected += 1;
            sol.lp.x[0] = orig_x0;
        }

        // 3. Basis duplicate forgery (if m >= 2)
        if (sol.bounded_basis) |*bb| {
            if (bb.basis.len >= 2) {
                const saved = bb.basis[0];
                bb.basis[0] = bb.basis[1];
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                bb.basis[0] = saved;
            }
        }

        // 4. NaN injection into proof.rc
        if (sol.lp.proof.rc.len > 0) {
            const saved = sol.lp.proof.rc[0];
            sol.lp.proof.rc[0] = std.math.nan(f64);
            tested += 1;
            if (!(try sol.verify(m, vtol))) rejected += 1;
            sol.lp.proof.rc[0] = saved;
        }

        // 5. Dual sign flip on active canonical dual
        for (sol.lp.proof.y, 0..) |yv, i| {
            if (yv < -1e-6) {
                sol.lp.proof.y[i] = -yv;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.y[i] = yv;
                break;
            }
        }
    } else if (sol.status == .infeasible) {
        for (sol.lp.proof.farkas, 0..) |fv, i| {
            if (fv > 0.0) {
                sol.lp.proof.farkas[i] = -fv;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.farkas[i] = 0.0;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.farkas[i] = fv;
                break;
            }
        }
    } else if (sol.status == .unbounded) {
        for (sol.lp.proof.ray, 0..) |rv, i| {
            if (rv > 0.0) {
                sol.lp.proof.ray[i] = -rv;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.ray[i] = 0.0;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.ray[i] = rv;
                break;
            }
        }
    }
    _ = g;
    return .{ .tested = tested, .rejected = rejected };
}

fn emitDualSolution(
    g: A,
    out: *W,
    id: usize,
    family: usize,
    step: usize,
    tag_name: []const u8,
    m: *const ex.Model,
    sol: *ex.dual_simplex.Solution,
    tol: f64,
    do_forgeries: bool,
) !void {
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;
    const ds_ver = try sol.verify(m, vtol);
    const lp_ver = sol.lp.verify(vtol);
    const can_ver = sol.lp.verifyCanonical(vtol);
    const forg: ForgeryCounts = if (do_forgeries) try runForgeries(g, m, sol, tol) else .{ .tested = 0, .rejected = 0 };

    try out.print(
        "{{\"tag\":\"L\",\"id\":{d},\"family\":{d},\"step\":{d},\"mode\":\"{s}\",\"status\":\"{s}\",\"ds_ver\":{},\"lp_ver\":{},\"can_ver\":{},\"cold\":{},\"ft_upd\":{d},\"ft_ref\":{d},\"dse\":{d},\"dse_ref\":{d},\"lu\":{d},\"p1\":{d},\"p2\":{d},\"bfrt\":{d},\"pre_app\":{},\"elim_v\":{d},\"elim_r\":{d},\"pre_fb\":{d},\"ft\":{d},\"fr\":{d}",
        .{
            id,
            family,
            step,
            tag_name,
            @tagName(sol.status),
            ds_ver,
            lp_ver,
            can_ver,
            sol.stats.used_cold_fallback,
            sol.stats.ft_updates,
            sol.stats.ft_refactors,
            sol.stats.dse_updates,
            sol.stats.dse_refreshes,
            sol.stats.lu_factorizations,
            sol.stats.phase1_pivots,
            sol.stats.phase2_pivots,
            sol.stats.bfrt_flips,
            sol.stats.presolve_applied,
            sol.stats.presolve_eliminated_vars,
            sol.stats.presolve_eliminated_rows,
            sol.stats.presolve_fallbacks,
            forg.tested,
            forg.rejected,
        },
    );
    try bitField(out, "obj", sol.objective);
    try bitField(out, "sobj", sol.source_objective);
    try vecField(out, "x", sol.lp.x);
    try vecField(out, "y", sol.lp.y);
    try vecField(out, "rc", sol.lp.rc);
    try vecField(out, "can_x", sol.lp.proof.x);
    try vecField(out, "can_y", sol.lp.proof.y);
    try vecField(out, "farkas", sol.lp.proof.farkas);
    try vecField(out, "ray", sol.lp.proof.ray);
    if (sol.basis_certificate) |*bc| {
        try usizeVecField(out, "bc_basis", bc.basis);
    } else {
        try out.writeAll(",\"bc_basis\":[]");
    }
    if (sol.bounded_basis) |*bb| {
        try usizeVecField(out, "bb_basis", bb.basis);
        try statusVecField(out, "bb_status", bb.col_status);
    } else {
        try out.writeAll(",\"bb_basis\":[],\"bb_status\":[]");
    }
    try out.writeAll("}\n");
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [16384]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Cold & 704f & FT/DSE & Presolve LP cases
    for (corpus.lp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        const opts = ex.dual_simplex.Options{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_forrest_tomlin = c.use_ft,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .exact_presolve = c.exact_presolve,
            .allow_cold_fallback = c.allow_cold_fallback,
        };
        var st = ex.dual_simplex.Stats{};
        var sol = try ex.dual_simplex.solveLp(g, &m, opts, &st);
        defer sol.deinit();
        try emitDualSolution(g, out, c.id, c.family, 0, if (c.exact_presolve) "presolve" else if (c.use_ft) "ft" else "eta", &m, &sol, c.tol, true);

        // If compare_baseline is set, also run raw unpresolved/eta baseline for direct parity check!
        if (c.compare_baseline) {
            var base_opts = opts;
            base_opts.exact_presolve = false;
            base_opts.use_forrest_tomlin = false;
            var st_b = ex.dual_simplex.Stats{};
            var sol_b = try ex.dual_simplex.solveLp(g, &m, base_opts, &st_b);
            defer sol_b.deinit();
            try emitDualSolution(g, out, c.id, c.family, 1, "baseline", &m, &sol_b, c.tol, false);
        }
    }

    // 2. Warm-start multi-step chains under FT + incremental DSE
    for (corpus.warm_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        const opts = ex.dual_simplex.Options{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_forrest_tomlin = true,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .allow_cold_fallback = false,
        };
        var st0 = ex.dual_simplex.Stats{};
        var sol0 = try ex.dual_simplex.solveLp(g, &m, opts, &st0);
        defer sol0.deinit();
        try emitDualSolution(g, out, c.id, c.family, 0, "warm_root", &m, &sol0, c.tol, true);

        var cur_model = try m.clone(g);
        defer cur_model.deinit();
        var cur_bb_opt: ?ex.dual_simplex.BoundedBasis = if (sol0.bounded_basis) |*b| try b.clone(g) else null;
        defer if (cur_bb_opt) |*b| b.deinit();

        for (c.steps, 1..) |step, step_idx| {
            var bcs: std.ArrayList(ex.dual_simplex.BoundChange) = .empty;
            defer bcs.deinit(g);
            for (step.bounds) |bc| {
                try bcs.append(g, .{
                    .variable = bc.j,
                    .lower = if (bc.set_lo) bc.lo else null,
                    .upper = if (bc.set_hi) bc.hi else null,
                });
            }
            var cuts: std.ArrayList(ex.dual_simplex.CutRow) = .empty;
            defer {
                for (cuts.items) |cr| g.free(cr.terms);
                cuts.deinit(g);
            }
            for (step.cuts) |ct| {
                const terms = try g.alloc(ex.model.Term, ct.terms.len);
                for (ct.terms, 0..) |t, k| terms[k] = .{ .variable = t.j, .coefficient = t.a };
                try cuts.append(g, .{ .terms = terms, .lower = ct.lo, .upper = ct.hi });
            }

            if (cur_bb_opt) |*bb| {
                var st_w = ex.dual_simplex.Stats{};
                var sol_w = try ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
                    g,
                    &cur_model,
                    .{ .bounded_basis = bb },
                    bcs.items,
                    cuts.items,
                    opts,
                    &st_w,
                );
                defer sol_w.deinit();
                try emitDualSolution(g, out, c.id, c.family, step_idx, "warm_step", &sol_w.lp.source, &sol_w, c.tol, true);

                // Advance model & basis if still optimal
                if (sol_w.status == .optimal and sol_w.bounded_basis != null) {
                    const next_m = try sol_w.lp.source.clone(g);
                    cur_model.deinit();
                    cur_model = next_m;
                    const next_bb = try sol_w.bounded_basis.?.clone(g);
                    bb.deinit();
                    cur_bb_opt = next_bb;
                } else {
                    break;
                }
            }
        }
    }

    // 3. MILP exact_structural_presolve cases (baseline vs exact_structural_presolve + threads=2 parity)
    for (corpus.milp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var sol_base = try ex.milp.solve(&m, .{ .tolerance = 1e-8, .exact_structural_presolve = false });
        defer sol_base.deinit();
        const base_feas = if (sol_base.status == .optimal) ex.milp.feasible(&m, sol_base.x, 0.0, true) else true;

        var sol_pre1 = try ex.milp.solve(&m, .{
            .tolerance = 1e-8,
            .exact_structural_presolve = true,
            .use_sparse_dual_reopt = true,
            .threads = 1,
        });
        defer sol_pre1.deinit();
        const pre1_feas = if (sol_pre1.status == .optimal) ex.milp.feasible(&m, sol_pre1.x, 0.0, true) else true;

        var sol_pre2 = try ex.milp.solve(&m, .{
            .tolerance = 1e-8,
            .exact_structural_presolve = true,
            .use_sparse_dual_reopt = true,
            .threads = 2,
        });
        defer sol_pre2.deinit();
        const pre2_feas = if (sol_pre2.status == .optimal) ex.milp.feasible(&m, sol_pre2.x, 0.0, true) else true;

        try out.print(
            "{{\"tag\":\"M\",\"id\":{d},\"family\":{d},\"b_st\":\"{s}\",\"p1_st\":\"{s}\",\"p2_st\":\"{s}\",\"b_feas\":{},\"p1_feas\":{},\"p2_feas\":{},\"elim_v\":{d},\"elim_r\":{d},\"pfb\":{d}",
            .{
                c.id,
                c.family,
                @tagName(sol_base.status),
                @tagName(sol_pre1.status),
                @tagName(sol_pre2.status),
                base_feas,
                pre1_feas,
                pre2_feas,
                sol_pre1.exact_structural_presolve_stats.eliminated_vars,
                sol_pre1.exact_structural_presolve_stats.eliminated_rows,
                sol_pre1.exact_structural_presolve_stats.postsolve_fallbacks,
            },
        );
        try bitField(out, "b_obj", sol_base.objective);
        try bitField(out, "p1_obj", sol_pre1.objective);
        try bitField(out, "p2_obj", sol_pre2.objective);
        try vecField(out, "p1_x", sol_pre1.x);
        try vecField(out, "p2_x", sol_pre2.x);
        try out.writeAll("}\n");
    }

    // 4. Forged singular / dual-violation basis witnesses (verifying unchanged public Solution.verify rejects 100%)
    for (corpus.singular_cases) |sc| {
        var m = try buildModel(g, sc.vars, sc.rows, false, 0.0);
        defer m.deinit();

        var sol = try ex.dual_simplex.solveLp(g, &m, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();

        // Replace bounded_basis and x/y/rc with the forged singular / dual-violating witness!
        var bb_ok = false;
        if (sol.bounded_basis) |*bb| {
            const orig_basis = try g.dupe(usize, bb.basis);
            defer g.free(orig_basis);
            const orig_cs = try g.dupe(ex.dual_simplex.VarStatus, bb.col_status);
            defer g.free(orig_cs);
            const orig_x = try g.dupe(f64, sol.lp.x);
            defer g.free(orig_x);
            const orig_y = try g.dupe(f64, sol.lp.y);
            defer g.free(orig_y);
            const orig_rc = try g.dupe(f64, sol.lp.rc);
            defer g.free(orig_rc);

            @memcpy(bb.basis, sc.basis);
            for (bb.col_status, sc.col_status) |*dst, s| dst.* = @enumFromInt(s);
            @memcpy(sol.lp.x, sc.x);
            @memcpy(sol.lp.y, sc.y);
            @memcpy(sol.lp.rc, sc.rc);

            bb_ok = try sol.verify(&m, 1e-6);

            @memcpy(bb.basis, orig_basis);
            @memcpy(bb.col_status, orig_cs);
            @memcpy(sol.lp.x, orig_x);
            @memcpy(sol.lp.y, orig_y);
            @memcpy(sol.lp.rc, orig_rc);
        }
        try out.print("{{\"tag\":\"S\",\"id\":{d},\"bb_ok\":{}}}\n", .{ sc.id, bb_ok });
    }

    try out.flush();
}
