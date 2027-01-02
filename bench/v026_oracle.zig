//! Emitter for bench/fraction_v026.py.
//! Zero mathematical oracle logic lives here: it executes public `extremum.dual_simplex`,
//! `extremum.exact_zero_half`, `extremum.exact_mir`, `extremum.exact_aggr_cuts`, and
//! `extremum.milp` APIs and emits binary64 bitstrings, basis indices, exact `ZeroHalfProof`
//! payloads, and forgery rejection counts for independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v026");
const A = std.mem.Allocator;
const W = std.Io.Writer;

fn writeHex(w: *W, v: f64) !void {
    const bits: u64 = @bitCast(v);
    try w.print("\"{x:0>16}\"", .{bits});
}

fn writeHexSlice(w: *W, s: []const f64) !void {
    try w.writeAll("[");
    for (s, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        try writeHex(w, v);
    }
    try w.writeAll("]");
}

fn writeUsizeSlice(w: *W, s: []const usize) !void {
    try w.writeAll("[");
    for (s, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d}", .{v});
    }
    try w.writeAll("]");
}

fn writeI128Slice(w: *W, s: []const i128) !void {
    try w.writeAll("[");
    for (s, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d}", .{v});
    }
    try w.writeAll("]");
}

fn buildModel(
    g: A,
    vars: []const corpus.VarSpec,
    rows: []const corpus.RowSpec,
    maximize: bool,
    offset: f64,
) !ex.Model {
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

fn testLpForgeries(m: *const ex.Model, sol: *ex.dual_simplex.Solution, tol: f64) ![2]usize {
    var total: usize = 0;
    var rej: usize = 0;
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;
    if (sol.status == .optimal and sol.lp.x.len > 0) {
        const orig = sol.lp.x[0];
        sol.lp.x[0] = orig + 1.0;
        total += 1;
        if (!(try sol.verify(m, vtol))) rej += 1;
        sol.lp.x[0] = orig;

        const orig_obj = sol.objective;
        sol.objective = orig_obj + 1.0;
        total += 1;
        if (!(try sol.verify(m, vtol))) rej += 1;
        sol.objective = orig_obj;

        if (sol.bounded_basis) |*bb| {
            if (bb.basis.len >= 2) {
                const saved = bb.basis[0];
                bb.basis[0] = bb.basis[1];
                total += 1;
                if (!(try sol.verify(m, vtol))) rej += 1;
                bb.basis[0] = saved;
            }
        }
    } else if (sol.status == .infeasible and sol.lp.proof.farkas.len > 0) {
        const orig = sol.lp.proof.farkas[0];
        sol.lp.proof.farkas[0] = -1.0;
        total += 1;
        if (!(try sol.verify(m, vtol))) rej += 1;
        sol.lp.proof.farkas[0] = orig;
    } else if (sol.status == .unbounded and sol.lp.proof.ray.len > 0) {
        const orig = sol.lp.proof.ray[0];
        sol.lp.proof.ray[0] = -1.0;
        total += 1;
        if (!(try sol.verify(m, vtol))) rej += 1;
        sol.lp.proof.ray[0] = orig;
    }
    return .{ total, rej };
}

/// Test source authentication and exact presentation fields, not alternative
/// numerical witnesses that legitimately lie within a requested LP tolerance.
fn testLpUlpForgeries(m: *const ex.Model, sol: *ex.dual_simplex.Solution, tol: f64) ![2]usize {
    var total: usize = 0;
    var rejected: usize = 0;
    var forged = try m.clone(sol.allocator);
    defer forged.deinit();
    const directions = [_]f64{ -ex.model.inf, ex.model.inf };
    for (forged.variables.items) |*v| {
        for ([_]*f64{ &v.lower, &v.upper, &v.cost }) |field| {
            const saved = field.*;
            if (!std.math.isFinite(saved)) continue;
            for (directions) |towards| {
                field.* = std.math.nextAfter(f64, saved, towards);
                total += 1;
                if (!(try sol.verify(&forged, tol))) rejected += 1;
            }
            field.* = saved;
        }
    }
    for (forged.constraints.items) |*row| {
        for ([_]*f64{ &row.lower, &row.upper }) |field| {
            const saved = field.*;
            if (!std.math.isFinite(saved)) continue;
            for (directions) |towards| {
                field.* = std.math.nextAfter(f64, saved, towards);
                total += 1;
                if (!(try sol.verify(&forged, tol))) rejected += 1;
            }
            field.* = saved;
        }
        for (row.terms) |*term| {
            const saved = term.coefficient;
            for (directions) |towards| {
                term.coefficient = std.math.nextAfter(f64, saved, towards);
                total += 1;
                if (!(try sol.verify(&forged, tol))) rejected += 1;
            }
            term.coefficient = saved;
        }
    }
    for ([_]*f64{ &sol.objective, &sol.source_objective }) |field| {
        const saved = field.*;
        for (directions) |towards| {
            field.* = std.math.nextAfter(f64, saved, towards);
            total += 1;
            if (!(try sol.verify(m, tol))) rejected += 1;
        }
        field.* = saved;
    }
    return .{ total, rejected };
}

fn testZeroHalfUlpForgeries(m: *const ex.Model, proof: *ex.exact_zero_half.ZeroHalfProof) ![2]usize {
    var total: usize = 0;
    var rejected: usize = 0;
    const directions = [_]f64{ -ex.model.inf, ex.model.inf };
    for (proof.terms) |*t| {
        const saved = t.coefficient;
        for (directions) |towards| {
            t.coefficient = std.math.nextAfter(f64, saved, towards);
            total += 1;
            if (!(try proof.verify(m))) rejected += 1;
        }
        t.coefficient = saved;
    }
    const saved_rhs = proof.rhs;
    for (directions) |towards| {
        proof.rhs = std.math.nextAfter(f64, saved_rhs, towards);
        total += 1;
        if (!(try proof.verify(m))) rejected += 1;
    }
    proof.rhs = saved_rhs;
    for (proof.source.constraints.items) |*row| {
        for (row.terms) |*t| {
            const saved = t.coefficient;
            for (directions) |towards| {
                t.coefficient = std.math.nextAfter(f64, saved, towards);
                total += 1;
                if (!(try proof.verify(m))) rejected += 1;
            }
            t.coefficient = saved;
        }
        for ([_]*f64{ &row.lower, &row.upper }) |field| {
            const saved = field.*;
            if (!std.math.isFinite(saved)) continue;
            for (directions) |towards| {
                field.* = std.math.nextAfter(f64, saved, towards);
                total += 1;
                if (!(try proof.verify(m))) rejected += 1;
            }
            field.* = saved;
        }
    }
    return .{ total, rejected };
}

fn writeLpRec(w: *W, m: *const ex.Model, sol: *ex.dual_simplex.Solution, st: *const ex.dual_simplex.Stats, tol: f64) !void {
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;
    const ver = try sol.verify(m, vtol);
    const fg = try testLpForgeries(m, sol, tol);
    const ulp = try testLpUlpForgeries(m, sol, vtol);
    try w.print(
        "{{\"st\":\"{s}\",\"ver\":{},\"cold\":{},\"ft\":{d},\"fr\":{d},\"ut\":{d},\"ur\":{d},\"p2\":{d},\"flips\":{d},\"pure\":{d},\"sp_picks\":{d},\"dirty\":{d},\"obj\":",
        .{
            @tagName(sol.status),
            ver,
            st.used_cold_fallback,
            fg[0],
            fg[1],
            ulp[0],
            ulp[1],
            st.phase2_pivots,
            st.bfrt_flips,
            st.bfrt_pure_flips,
            st.sparse_pricing_picks,
            st.pricing_dirty_updates,
        },
    );
    try writeHex(w, sol.objective);
    try w.writeAll(",\"sobj\":");
    try writeHex(w, sol.source_objective);
    try w.writeAll(",\"x\":");
    try writeHexSlice(w, sol.lp.x);
    try w.writeAll(",\"y\":");
    try writeHexSlice(w, sol.lp.y);
    try w.writeAll(",\"rc\":");
    try writeHexSlice(w, sol.lp.rc);
    try w.writeAll(",\"cx\":");
    try writeHexSlice(w, sol.lp.proof.x);
    try w.writeAll(",\"cy\":");
    try writeHexSlice(w, sol.lp.proof.y);
    try w.writeAll(",\"crc\":");
    try writeHexSlice(w, sol.lp.proof.rc);
    try w.writeAll(",\"farkas\":");
    try writeHexSlice(w, sol.lp.proof.farkas);
    try w.writeAll(",\"ray\":");
    try writeHexSlice(w, sol.lp.proof.ray);
    try w.writeAll(",\"bb\":");
    if (sol.bounded_basis) |*bb| {
        try writeUsizeSlice(w, bb.basis);
    } else {
        try w.writeAll("[]");
    }
    try w.writeAll(",\"cb\":");
    if (sol.basis_certificate) |*bc| {
        try writeUsizeSlice(w, bc.basis);
    } else {
        try w.writeAll("[]");
    }
    try w.writeAll("}");
}

fn writeProofRec(w: *W, m: *const ex.Model, p: *const ex.exact_zero_half.ZeroHalfProof) !void {
    const zv = try p.verify(m);
    try w.print(
        "{{\"zig_ver\":{},\"adj_rhs\":{d},\"int_rhs\":{d},\"norm_gcd\":{d},\"rows\":[",
        .{ zv, p.adj_rhs, p.int_rhs, p.norm_gcd },
    );
    for (p.rows, 0..) |rr, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{{\"row\":{d},\"sign\":{d}}}", .{ rr.row, @intFromEnum(rr.sign) });
    }
    try w.writeAll("],\"row_scales\":");
    try writeI128Slice(w, p.row_scales);
    try w.writeAll(",\"adjusts\":[");
    for (p.adjusts, 0..) |ak, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d}", .{@intFromEnum(ak)});
    }
    try w.writeAll("],\"adj_coeffs\":");
    try writeI128Slice(w, p.adj_coeffs);
    try w.writeAll(",\"int_coeffs\":");
    try writeI128Slice(w, p.int_coeffs);
    try w.writeAll(",\"cut_terms\":[");
    for (p.terms, 0..) |t, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{{\"v\":{d},\"c\":", .{t.variable});
        try writeHex(w, t.coefficient);
        try w.writeAll("}");
    }
    try w.writeAll("],\"cut_rhs\":");
    try writeHex(w, p.rhs);
    try w.writeAll("}");
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [65536]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const w = &writer.interface;

    // Family 0: Koberstein BFRT + Pure Zero-Cost Flips + Dirty-Row Dual Pricing Cold LPs.
    for (corpus.lp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var st_bh = ex.dual_simplex.Stats{};
        var sol_bh = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_bfrt = true,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = true,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .allow_cold_fallback = false,
        }, &st_bh);
        defer sol_bh.deinit();

        var st_nb = ex.dual_simplex.Stats{};
        var sol_nb = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_bfrt = false,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = true,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .allow_cold_fallback = false,
        }, &st_nb);
        defer sol_nb.deinit();

        var st_bd = ex.dual_simplex.Stats{};
        var sol_bd = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_bfrt = true,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = false,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .allow_cold_fallback = false,
        }, &st_bd);
        defer sol_bd.deinit();

        try w.print("{{\"id\":{d},\"fam\":0,\"bh\":", .{c.id});
        try writeLpRec(w, &m, &sol_bh, &st_bh, c.tol);
        try w.writeAll(",\"nb\":");
        try writeLpRec(w, &m, &sol_nb, &st_nb, c.tol);
        try w.writeAll(",\"bd\":");
        try writeLpRec(w, &m, &sol_bd, &st_bd, c.tol);
        try w.writeAll("}\n");
    }

    // Family 1: Warm-Start Bound & Cut Reoptimization Chains under BFRT + Dirty-Row Pricing.
    for (corpus.warm_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();
        var st0 = ex.dual_simplex.Stats{};
        var cur = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .use_bfrt = true,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = true,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .allow_cold_fallback = false,
        }, &st0);
        defer cur.deinit();

        try w.print("{{\"id\":{d},\"fam\":1,\"steps\":[", .{c.id});
        for (c.steps, 0..) |step, s_idx| {
            if (s_idx > 0) try w.writeAll(",");
            var bcs: std.ArrayList(ex.dual_simplex.BoundChange) = .empty;
            defer bcs.deinit(g);
            for (step.bounds) |b| {
                try bcs.append(g, .{
                    .variable = b.j,
                    .lower = if (b.set_lo) b.lo else null,
                    .upper = if (b.set_hi) b.hi else null,
                });
            }
            var cuts_list: std.ArrayList(ex.dual_simplex.CutRow) = .empty;
            defer cuts_list.deinit(g);
            var term_bufs: std.ArrayList([]ex.model.Term) = .empty;
            defer {
                for (term_bufs.items) |tb| g.free(tb);
                term_bufs.deinit(g);
            }
            for (step.cuts) |cut_r| {
                const tb = try g.alloc(ex.model.Term, cut_r.terms.len);
                for (cut_r.terms, 0..) |t, k| tb[k] = .{ .variable = t.j, .coefficient = t.a };
                try term_bufs.append(g, tb);
                try cuts_list.append(g, .{ .terms = tb, .lower = cut_r.lo, .upper = cut_r.hi });
            }

            var m_next = try m.clone(g);
            var mn_owned = true;
            errdefer if (mn_owned) m_next.deinit();
            for (bcs.items) |bc| {
                if (bc.lower) |lv| m_next.variables.items[bc.variable].lower = @max(m_next.variables.items[bc.variable].lower, lv);
                if (bc.upper) |uv| m_next.variables.items[bc.variable].upper = @min(m_next.variables.items[bc.variable].upper, uv);
            }
            for (cuts_list.items) |cr| _ = try m_next.addConstraint(cr.terms, cr.lower, cr.upper);

            var st_s = ex.dual_simplex.Stats{};
            var sol_s = try ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
                g,
                &m,
                .{ .dual_solution = &cur },
                bcs.items,
                cuts_list.items,
                .{
                    .tolerance = c.tol,
                    .dual_tolerance = c.tol,
                    .use_bfrt = true,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = true,
                    .lu_max_updates = c.lu_max_updates,
                    .dse_refresh_interval = c.dse_refresh,
                    .allow_cold_fallback = false,
                },
                &st_s,
            );
            try writeLpRec(w, &m_next, &sol_s, &st_s, c.tol);
            if (sol_s.status == .optimal) {
                cur.deinit();
                cur = sol_s;
                m.deinit();
                m = m_next;
                mn_owned = false;
            } else {
                sol_s.deinit();
                m_next.deinit();
                mn_owned = false;
            }
        }
        try w.writeAll("]}\n");
    }

    // Family 2: Exact-Rational `{0, 1/2}`-CG Cuts (deriveSubset + separateVerifiedOnOriginal).
    for (corpus.zh_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        const orig_rows = m.constraints.items.len;

        var mir_st = ex.exact_mir.Stats{};
        var m_mir = try m.clone(g);
        defer m_mir.deinit();
        const mir_added = try ex.exact_mir.separate(&m_mir, &lp, 16, .{}, &mir_st);

        var aggr_st = ex.exact_aggr_cuts.Stats{};
        var m_aggr = try m.clone(g);
        defer m_aggr.deinit();
        const aggr_added = try ex.exact_aggr_cuts.separateVerifiedOnOriginal(&m_aggr, &m, &lp, 16, .{}, &aggr_st);

        var zh_st = ex.exact_zero_half.Stats{};
        var m_zh = try m.clone(g);
        defer m_zh.deinit();
        const zh_added = try ex.exact_zero_half.separateVerifiedOnOriginal(&m_zh, &m, &lp, 16, .{}, &zh_st);

        var refs: std.ArrayList(ex.exact_zero_half.RowRef) = .empty;
        defer refs.deinit(g);
        for (c.subset) |sr| {
            try refs.append(g, .{ .row = sr.row, .sign = if (sr.sign == 0) .upper else .lower });
        }
        var sub_p = try ex.exact_zero_half.deriveSubset(g, &m, refs.items, lp.x, .{}, null);
        defer sub_p.deinit();

        var fg_t: usize = 0;
        var fg_r: usize = 0;
        {
            var f = sub_p;
            f.int_rhs -= 1;
            fg_t += 1;
            if (!(try f.verify(&m))) fg_r += 1;

            f = sub_p;
            f.adj_rhs += 1;
            fg_t += 1;
            if (!(try f.verify(&m))) fg_r += 1;

            f = sub_p;
            f.norm_gcd += 1;
            fg_t += 1;
            if (!(try f.verify(&m))) fg_r += 1;

            f = sub_p;
            f.rhs -= 1.0;
            fg_t += 1;
            if (!(try f.verify(&m))) fg_r += 1;
        }

        const ulp = try testZeroHalfUlpForgeries(&m, &sub_p);
        try w.print(
            "{{\"id\":{d},\"fam\":2,\"mir\":{d},\"aggr\":{d},\"zh\":{d},\"ft\":{d},\"fr\":{d},\"ut\":{d},\"ur\":{d},\"x\":",
            .{ c.id, mir_added, aggr_added, zh_added, fg_t, fg_r, ulp[0], ulp[1] },
        );
        try writeHexSlice(w, lp.x);
        try w.writeAll(",\"sub\":");
        try writeProofRec(w, &m, &sub_p);
        try w.writeAll(",\"sep_cuts\":[");
        for (m_zh.constraints.items[orig_rows..], 0..) |cr, i| {
            if (i > 0) try w.writeAll(",");
            try w.writeAll("{\"terms\":[");
            for (cr.terms, 0..) |t, ti| {
                if (ti > 0) try w.writeAll(",");
                try w.print("{{\"v\":{d},\"c\":", .{t.variable});
                try writeHex(w, t.coefficient);
                try w.writeAll("}");
            }
            try w.writeAll("],\"rhs\":");
            try writeHex(w, cr.upper);
            try w.writeAll("}");
        }
        try w.writeAll("]}\n");
    }

    // Family 3: Opt-In MILP exact_zero_half_cuts=true (1T == 2T) vs default false.
    for (corpus.milp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var s_base = try ex.milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .use_sparse_dual_reopt = true,
        });
        defer s_base.deinit();

        var s_zh1 = try ex.milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .exact_zero_half_cuts = true,
            .exact_zero_half_cuts_max_rounds = 2,
            .exact_zero_half_cuts_node_max_depth = c.node_depth,
            .exact_zero_half_cuts_options = .{ .max_cuts_per_round = 16 },
            .use_sparse_dual_reopt = true,
            .threads = 1,
        });
        defer s_zh1.deinit();

        var s_zh2 = try ex.milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .exact_zero_half_cuts = true,
            .exact_zero_half_cuts_max_rounds = 2,
            .exact_zero_half_cuts_node_max_depth = c.node_depth,
            .exact_zero_half_cuts_options = .{ .max_cuts_per_round = 16 },
            .use_sparse_dual_reopt = true,
            .threads = 2,
        });
        defer s_zh2.deinit();

        const f_base = ex.milp.feasible(&m, s_base.x, 0.0, true);
        const f_zh1 = ex.milp.feasible(&m, s_zh1.x, 0.0, true);
        const f_zh2 = ex.milp.feasible(&m, s_zh2.x, 0.0, true);

        try w.print(
            "{{\"id\":{d},\"fam\":3,\"st_b\":\"{s}\",\"st_1\":\"{s}\",\"st_2\":\"{s}\",\"fb\":{},\"f1\":{},\"f2\":{},\"nb\":{d},\"n1\":{d},\"n2\":{d},\"c1\":{d},\"c2\":{d},\"ob\":",
            .{
                c.id,
                @tagName(s_base.status),
                @tagName(s_zh1.status),
                @tagName(s_zh2.status),
                f_base,
                f_zh1,
                f_zh2,
                s_base.nodes,
                s_zh1.nodes,
                s_zh2.nodes,
                s_zh1.exact_zero_half_cuts_stats.admitted,
                s_zh2.exact_zero_half_cuts_stats.admitted,
            },
        );
        try writeHex(w, s_base.objective);
        try w.writeAll(",\"o1\":");
        try writeHex(w, s_zh1.objective);
        try w.writeAll(",\"o2\":");
        try writeHex(w, s_zh2.objective);
        try w.writeAll(",\"bb\":");
        try writeHex(w, s_base.best_bound);
        try w.writeAll(",\"b1\":");
        try writeHex(w, s_zh1.best_bound);
        try w.writeAll(",\"b2\":");
        try writeHex(w, s_zh2.best_bound);
        try w.writeAll(",\"x1\":");
        try writeHexSlice(w, s_zh1.x);
        try w.writeAll(",\"x2\":");
        try writeHexSlice(w, s_zh2.x);
        try w.writeAll("}\n");
    }

    // Family 4: Forged Singular Basis Witnesses & Adversarial ZeroHalfProof Forgeries.
    for (corpus.forgery_cases) |fc| {
        var m = try buildModel(g, fc.vars, fc.rows, false, 0.0);
        defer m.deinit();

        if (fc.is_basis) {
            var sol = try ex.dual_simplex.solveLp(g, &m, .{
                .tolerance = 1e-8,
                .dual_tolerance = 1e-8,
                .use_bfrt = true,
                .use_hyper_sparse = true,
            }, null);
            defer sol.deinit();
            var accepted = false;
            if (sol.bounded_basis) |*bb| {
                if (bb.basis.len == fc.basis.len and bb.col_status.len == fc.col_status.len) {
                    for (fc.basis, 0..) |bv, k| bb.basis[k] = bv;
                    for (fc.col_status, 0..) |sv, k| bb.col_status[k] = @enumFromInt(sv);
                    if (sol.lp.x.len == fc.x.len) @memcpy(sol.lp.x, fc.x);
                    if (sol.lp.y.len == fc.y.len) @memcpy(sol.lp.y, fc.y);
                    if (sol.lp.rc.len == fc.rc.len) @memcpy(sol.lp.rc, fc.rc);
                    accepted = try sol.verify(&m, 1e-6);
                }
            }
            try w.print("{{\"id\":{d},\"fam\":4,\"kind\":\"basis\",\"accepted\":{}}}\n", .{ fc.id, accepted });
        } else {
            var lp = try m.solveLp(.{});
            defer lp.deinit();
            const refs = [_]ex.exact_zero_half.RowRef{
                .{ .row = 0, .sign = .upper },
                .{ .row = 1, .sign = .upper },
                .{ .row = 2, .sign = .upper },
            };
            var p = try ex.exact_zero_half.deriveSubset(g, &m, &refs, lp.x, .{}, null);
            defer p.deinit();
            var forged = p;
            var bad_scales = [_]i128{ 2, 1, 1 };
            var dup_rows = [_]ex.exact_zero_half.RowRef{
                .{ .row = 0, .sign = .upper },
                .{ .row = 0, .sign = .upper },
                .{ .row = 2, .sign = .upper },
            };
            var oob_rows = [_]ex.exact_zero_half.RowRef{
                .{ .row = 0, .sign = .upper },
                .{ .row = 1, .sign = .upper },
                .{ .row = 99, .sign = .upper },
            };
            var bad_adj = [_]ex.exact_zero_half.BoundAdjust{ .lower_half, .none, .none };
            var bad_terms = [_]ex.model.Term{
                .{ .variable = 0, .coefficient = 2.0 },
                .{ .variable = 1, .coefficient = 1.0 },
                .{ .variable = 2, .coefficient = 1.0 },
            };
            switch (fc.variant) {
                0 => forged.int_rhs = 0,
                1 => forged.adj_rhs = 2,
                2 => forged.row_scales = &bad_scales,
                3 => forged.norm_gcd = 2,
                4 => forged.rows = &dup_rows,
                5 => forged.rows = &oob_rows,
                6 => forged.adjusts = &bad_adj,
                7 => forged.terms = &bad_terms,
                else => forged.rhs = 0.5,
            }
            const accepted = try forged.verify(&m);
            try w.print("{{\"id\":{d},\"fam\":4,\"kind\":\"zh_proof\",\"accepted\":{}}}\n", .{ fc.id, accepted });
        }
    }

    try w.flush();
}
