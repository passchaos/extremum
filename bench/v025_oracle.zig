//! Emitter for bench/fraction_v025.py.
//! Zero mathematical oracle logic lives here: it executes public `extremum.dual_simplex`,
//! `extremum.exact_aggr_cuts`, and `extremum.milp` APIs and emits binary64 bitstrings,
//! basis indices, exact `AggrMirProof` rational payloads, and forgery check counts for
//! independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v025");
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

fn i128VecField(out: *W, key: []const u8, values: []const i128) !void {
    try out.print(",\"{s}\":[", .{key});
    for (values, 0..) |v, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("\"{d}\"", .{v});
    }
    try out.writeByte(']');
}

fn ratField(out: *W, key: []const u8, q: ex.exact_aggr_cuts.R) !void {
    try out.print(",\"{s}\":[\"{d}\",\"{d}\"]", .{ key, q.num, q.den });
}

fn ratVecField(out: *W, key: []const u8, values: []const ex.exact_aggr_cuts.R) !void {
    try out.print(",\"{s}\":[", .{key});
    for (values, 0..) |q, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("[\"{d}\",\"{d}\"]", .{ q.num, q.den });
    }
    try out.writeByte(']');
}

fn shiftVecField(out: *W, key: []const u8, values: []const ex.exact_aggr_cuts.BoundShift) !void {
    try out.print(",\"{s}\":[", .{key});
    for (values, 0..) |sh, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("\"{s}\"", .{@tagName(sh)});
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

fn runLpForgeries(m: *const ex.Model, sol: *ex.dual_simplex.Solution, tol: f64) !ForgeryCounts {
    var tested: usize = 0;
    var rejected: usize = 0;
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;

    if (sol.status == .optimal) {
        const orig_obj = sol.objective;
        sol.objective = orig_obj + 0.25;
        tested += 1;
        if (!(try sol.verify(m, vtol))) rejected += 1;
        sol.objective = orig_obj;

        if (sol.lp.x.len > 0) {
            const orig_x0 = sol.lp.x[0];
            sol.lp.x[0] = orig_x0 + 1.0;
            tested += 1;
            if (!(try sol.verify(m, vtol))) rejected += 1;
            sol.lp.x[0] = orig_x0;
        }

        if (sol.bounded_basis) |*bb| {
            if (bb.basis.len >= 2) {
                const saved = bb.basis[0];
                bb.basis[0] = bb.basis[1];
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                bb.basis[0] = saved;
            }
        }

        if (sol.lp.proof.rc.len > 0) {
            const saved = sol.lp.proof.rc[0];
            sol.lp.proof.rc[0] = std.math.nan(f64);
            tested += 1;
            if (!(try sol.verify(m, vtol))) rejected += 1;
            sol.lp.proof.rc[0] = saved;
        }

        for (sol.lp.proof.y, 0..) |yv, i| {
            if (yv < -1e-6) {
                sol.lp.proof.y[i] = -yv;
                tested += 1;
                if (!(try sol.verify(m, vtol))) rejected += 1;
                sol.lp.proof.y[i] = yv;
                break;
            }
        }
    } else if (sol.status == .infeasible and sol.lp.proof.farkas.len > 0) {
        const saved = sol.lp.proof.farkas[0];
        sol.lp.proof.farkas[0] = -1.0;
        tested += 1;
        if (!(try sol.verify(m, vtol))) rejected += 1;
        sol.lp.proof.farkas[0] = saved;
    } else if (sol.status == .unbounded and sol.lp.proof.ray.len > 0) {
        const saved = sol.lp.proof.ray[0];
        sol.lp.proof.ray[0] = -1.0;
        tested += 1;
        if (!(try sol.verify(m, vtol))) rejected += 1;
        sol.lp.proof.ray[0] = saved;
    }
    return .{ .tested = tested, .rejected = rejected };
}

fn runAggrProofForgeries(m: *ex.Model, proof: *ex.exact_aggr_cuts.AggrMirProof) !ForgeryCounts {
    var tested: usize = 0;
    var rejected: usize = 0;

    // 1. row_1 == row_2
    {
        const s = proof.row_2;
        proof.row_2 = proof.row_1;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.row_2 = s;
    }
    // 2. Non-positive multiplier
    {
        const s = proof.mult_1;
        proof.mult_1 = 0;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.mult_1 = -s;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.mult_1 = s;
    }
    // 3. Non-primitive multipliers gcd(2*m1, 2*m2) == 2 != 1
    {
        const s1 = proof.mult_1;
        const s2 = proof.mult_2;
        proof.mult_1 = s1 * 2;
        proof.mult_2 = s2 * 2;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.mult_1 = s1;
        proof.mult_2 = s2;
    }
    // 4. Perturbed int_rhs & rhs
    {
        proof.int_rhs -= 1;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.int_rhs += 1;

        proof.rhs -= 0.5;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.rhs += 0.5;
    }
    // 5. Dropped term
    if (proof.terms.len >= 1) {
        const st = proof.terms;
        proof.terms = st[0 .. st.len - 1];
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        proof.terms = st;
    }
    // 6. Forged shift on first active variable
    for (proof.shifts, 0..) |sh, j| {
        if (sh != .none) {
            proof.shifts[j] = if (sh == .lower) .upper else .lower;
            tested += 1;
            if (!(try proof.verify(m))) rejected += 1;
            proof.shifts[j] = sh;
            break;
        }
    }
    // 7. -0.0 mutation on model objective_offset
    {
        const saved_off = m.objective_offset;
        const mutated_off: f64 = if (@as(u64, @bitCast(saved_off)) == 0) -0.0 else saved_off + 1.0;
        m.objective_offset = mutated_off;
        tested += 1;
        if (!(try proof.verify(m))) rejected += 1;
        m.objective_offset = saved_off;
    }
    return .{ .tested = tested, .rejected = rejected };
}

fn emitLpRecord(
    out: *W,
    id: usize,
    family: usize,
    step: usize,
    m: *const ex.Model,
    sol: *ex.dual_simplex.Solution,
    st: ex.dual_simplex.Stats,
    tol: f64,
) !void {
    const vtol = if (sol.status == .optimal) 100.0 * tol else tol;
    const verified = try sol.verify(m, vtol);
    const forg = try runLpForgeries(m, sol, tol);

    try out.print(
        "{{\"tag\":\"L\",\"id\":{d},\"fam\":{d},\"step\":{d},\"st\":\"{s}\",\"ver\":{},\"cold\":{},\"p1\":{d},\"p2\":{d},\"lu\":{d},\"lu_nnz\":{d},\"ft_u\":{d},\"f_sp\":{d},\"b_sp\":{d},\"ft\":{d},\"fr\":{d}",
        .{
            id,
            family,
            step,
            @tagName(sol.status),
            verified,
            st.used_cold_fallback,
            st.phase1_pivots,
            st.phase2_pivots,
            st.lu_factorizations,
            st.lu_nnz,
            st.ft_updates,
            st.ftran_sparse_calls,
            st.btran_sparse_calls,
            forg.tested,
            forg.rejected,
        },
    );
    try bitField(out, "obj", sol.objective);
    try bitField(out, "sobj", sol.source_objective);
    try vecField(out, "x", sol.lp.x);
    try vecField(out, "y", sol.lp.y);
    try vecField(out, "rc", sol.lp.rc);
    try vecField(out, "cx", sol.lp.proof.x);
    try vecField(out, "cy", sol.lp.proof.y);
    try vecField(out, "crc", sol.lp.proof.rc);
    try vecField(out, "farkas", sol.lp.proof.farkas);
    try vecField(out, "ray", sol.lp.proof.ray);
    if (sol.bounded_basis) |*bb| {
        try usizeVecField(out, "bb", bb.basis);
        try statusVecField(out, "bs", bb.col_status);
    }
    if (sol.basis_certificate) |*bc| {
        try usizeVecField(out, "cb", bc.basis);
        try bitField(out, "res", bc.max_basis_residual);
    }
    try out.writeAll("}\n");
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [65536]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // Family 0: Hyper-sparse Gilbert-Peierls vs Dense FTRAN/BTRAN cold LPs + Markowitz LU.
    for (corpus.lp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var st_h = ex.dual_simplex.Stats{};
        var sol_h = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = true,
            .allow_cold_fallback = false,
        }, &st_h);
        defer sol_h.deinit();
        try emitLpRecord(out, c.id, c.family, 0, &m, &sol_h, st_h, c.tol);

        if (c.run_dense_parity) {
            var st_d = ex.dual_simplex.Stats{};
            var sol_d = try ex.dual_simplex.solveLp(g, &m, .{
                .tolerance = c.tol,
                .dual_tolerance = c.tol,
                .lu_max_updates = c.lu_max_updates,
                .dse_refresh_interval = c.dse_refresh,
                .use_forrest_tomlin = true,
                .use_hyper_sparse = false,
                .allow_cold_fallback = false,
            }, &st_d);
            defer sol_d.deinit();
            try emitLpRecord(out, c.id, c.family, 1, &m, &sol_d, st_d, c.tol);
        }
    }

    // Family 1: Warm-start bound tightening + cut appending chains under hyper-sparse FT+DSE.
    for (corpus.warm_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();
        var st0 = ex.dual_simplex.Stats{};
        var cur = try ex.dual_simplex.solveLp(g, &m, .{
            .tolerance = c.tol,
            .dual_tolerance = c.tol,
            .lu_max_updates = c.lu_max_updates,
            .dse_refresh_interval = c.dse_refresh,
            .use_forrest_tomlin = true,
            .use_hyper_sparse = true,
            .allow_cold_fallback = false,
        }, &st0);
        defer cur.deinit();
        try emitLpRecord(out, c.id, c.family, 0, &m, &cur, st0, c.tol);

        for (c.steps, 1..) |step, s_idx| {
            var bcs: std.ArrayList(ex.dual_simplex.BoundChange) = .empty;
            defer bcs.deinit(g);
            for (step.bounds) |b| {
                try bcs.append(g, .{
                    .variable = b.j,
                    .lower = if (b.set_lo) b.lo else null,
                    .upper = if (b.set_hi) b.hi else null,
                });
            }
            var cuts: std.ArrayList(ex.dual_simplex.CutRow) = .empty;
            defer cuts.deinit(g);
            var term_bufs: std.ArrayList([]ex.model.Term) = .empty;
            defer {
                for (term_bufs.items) |tb| g.free(tb);
                term_bufs.deinit(g);
            }
            for (step.cuts) |cut_r| {
                const tb = try g.alloc(ex.model.Term, cut_r.terms.len);
                for (cut_r.terms, 0..) |t, k| tb[k] = .{ .variable = t.j, .coefficient = t.a };
                try term_bufs.append(g, tb);
                try cuts.append(g, .{ .terms = tb, .lower = cut_r.lo, .upper = cut_r.hi });
            }

            var m_next = try m.clone(g);
            var mn_owned = true;
            errdefer if (mn_owned) m_next.deinit();
            for (bcs.items) |bc| {
                if (bc.lower) |lv| m_next.variables.items[bc.variable].lower = @max(m_next.variables.items[bc.variable].lower, lv);
                if (bc.upper) |uv| m_next.variables.items[bc.variable].upper = @min(m_next.variables.items[bc.variable].upper, uv);
            }
            for (cuts.items) |cr| _ = try m_next.addConstraint(cr.terms, cr.lower, cr.upper);

            var st_s = ex.dual_simplex.Stats{};
            var sol_s = try ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
                g,
                &m,
                .{ .dual_solution = &cur },
                bcs.items,
                cuts.items,
                .{
                    .tolerance = c.tol,
                    .dual_tolerance = c.tol,
                    .lu_max_updates = c.lu_max_updates,
                    .dse_refresh_interval = c.dse_refresh,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = true,
                    .allow_cold_fallback = false,
                },
                &st_s,
            );
            try emitLpRecord(out, c.id, c.family, s_idx, &m_next, &sol_s, st_s, c.tol);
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
    }

    // Family 2: Exact-rational 2-row aggregated MIR cuts (explicit derivePair + batch separate).
    for (corpus.aggr_cases) |c| {
        var orig = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer orig.deinit();

        var lp = try orig.solveLp(.{});
        defer lp.deinit();

        // Explicit pair proof if specified (r1 != r2).
        if (c.check_pair) {
            const s1: ex.exact_aggr_cuts.RowSign = if (c.sign_1 == 0) .upper else .lower;
            const s2: ex.exact_aggr_cuts.RowSign = if (c.sign_2 == 0) .upper else .lower;
            const cvar: ?usize = if (c.has_cvar) c.cvar else null;
            var st_p = ex.exact_aggr_cuts.Stats{};
            if (ex.exact_aggr_cuts.derivePair(g, &orig, c.row_1, s1, c.row_2, s2, c.mult_1, c.mult_2, cvar, lp.x, .{}, &st_p)) |proof_val| {
                var proof = proof_val;
                defer proof.deinit();
                const ver = try proof.verify(&orig);
                const forg = try runAggrProofForgeries(&orig, &proof);
                try out.print(
                    "{{\"tag\":\"A\",\"id\":{d},\"mode\":\"pair\",\"ok\":true,\"ver\":{},\"r1\":{d},\"s1\":\"{s}\",\"m1\":\"{d}\",\"r2\":{d},\"s2\":\"{s}\",\"m2\":\"{d}\",\"ft\":{d},\"fr\":{d}",
                    .{ c.id, ver, proof.row_1, @tagName(proof.sign_1), proof.mult_1, proof.row_2, @tagName(proof.sign_2), proof.mult_2, forg.tested, forg.rejected },
                );
                if (proof.canceled_var) |cv| {
                    try out.print(",\"cvar\":{d}", .{cv});
                } else {
                    try out.writeAll(",\"cvar\":null");
                }
                try vecField(out, "xlp", lp.x);
                try shiftVecField(out, "shifts", proof.shifts);
                try ratField(out, "div", proof.divisor);
                try ratVecField(out, "mir_c", proof.mir_coeffs);
                try ratField(out, "mir_rhs", proof.mir_rhs);
                try ratVecField(out, "src_c", proof.source_coeffs);
                try ratField(out, "src_rhs", proof.source_rhs);
                try ratField(out, "scale", proof.scale);
                try i128VecField(out, "int_c", proof.int_coeffs);
                try out.print(",\"int_rhs\":\"{d}\"", .{proof.int_rhs});
                try bitField(out, "rhs", proof.rhs);
                try out.writeAll(",\"terms\":[");
                for (proof.terms, 0..) |t, k| {
                    if (k != 0) try out.writeByte(',');
                    try out.print("[{d},\"{x:0>16}\"]", .{ t.variable, @as(u64, @bitCast(t.coefficient)) });
                }
                try out.writeAll("]}\n");
            } else |err| {
                try out.print("{{\"tag\":\"A\",\"id\":{d},\"mode\":\"pair\",\"ok\":false,\"err\":\"{s}\"}}\n", .{ c.id, @errorName(err) });
            }
        }

        // Batch `separateVerifiedOnOriginal` on cloned target.
        var target = try orig.clone(g);
        defer target.deinit();
        const base_rows = target.constraints.items.len;
        var st_b = ex.exact_aggr_cuts.Stats{};
        const added = try ex.exact_aggr_cuts.separateVerifiedOnOriginal(&target, &orig, &lp, 8, .{}, &st_b);
        try out.print("{{\"tag\":\"B\",\"id\":{d},\"added\":{d},\"rej\":{d}", .{ c.id, added, st_b.rejected_source });
        try vecField(out, "xlp", lp.x);
        try out.writeAll(",\"cuts\":[");
        for (target.constraints.items[base_rows..], 0..) |row, k| {
            if (k != 0) try out.writeByte(',');
            try out.print("{{\"rhs\":\"{x:0>16}\",\"terms\":[", .{@as(u64, @bitCast(row.upper))});
            for (row.terms, 0..) |t, ti| {
                if (ti != 0) try out.writeByte(',');
                try out.print("[{d},\"{x:0>16}\"]", .{ t.variable, @as(u64, @bitCast(t.coefficient)) });
            }
            try out.writeAll("]}");
        }
        try out.writeAll("]}\n");
    }

    // Family 3: Opt-in MILP exact_aggr_cuts=true (1T & 2T) vs exact_aggr_cuts=false (default compat).
    for (corpus.milp_cases) |c| {
        var m = try buildModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();

        var s_base = try ex.milp.solve(&m, .{ .cuts = false, .branching = .pseudocost, .threads = 1 });
        defer s_base.deinit();
        var s_aggr1 = try ex.milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .exact_aggr_cuts = true,
            .exact_aggr_cuts_max_rounds = 2,
            .exact_aggr_cuts_node_max_depth = 1,
            .use_sparse_dual_reopt = true,
            .threads = 1,
        });
        defer s_aggr1.deinit();
        var s_aggr2 = try ex.milp.solve(&m, .{
            .cuts = false,
            .branching = .pseudocost,
            .exact_aggr_cuts = true,
            .exact_aggr_cuts_max_rounds = 2,
            .exact_aggr_cuts_node_max_depth = 1,
            .use_sparse_dual_reopt = true,
            .threads = 2,
        });
        defer s_aggr2.deinit();

        const f_base = s_base.status != .optimal or ex.milp.feasible(&m, s_base.x, 0.0, true);
        const f_a1 = s_aggr1.status != .optimal or ex.milp.feasible(&m, s_aggr1.x, 0.0, true);
        const f_a2 = s_aggr2.status != .optimal or ex.milp.feasible(&m, s_aggr2.x, 0.0, true);

        try out.print(
            "{{\"tag\":\"M\",\"id\":{d},\"fam\":{d},\"sb\":\"{s}\",\"sa1\":\"{s}\",\"sa2\":\"{s}\",\"fb\":{},\"fa1\":{},\"fa2\":{},\"nb\":{d},\"na1\":{d},\"cuts_b\":{d},\"cuts_a1\":{d}",
            .{
                c.id,
                c.family,
                @tagName(s_base.status),
                @tagName(s_aggr1.status),
                @tagName(s_aggr2.status),
                f_base,
                f_a1,
                f_a2,
                s_base.nodes,
                s_aggr1.nodes,
                s_base.exact_aggr_cuts_stats.admitted,
                s_aggr1.exact_aggr_cuts_stats.admitted,
            },
        );
        try bitField(out, "ob", s_base.objective);
        try bitField(out, "oa1", s_aggr1.objective);
        try bitField(out, "oa2", s_aggr2.objective);
        try vecField(out, "xb", s_base.x);
        try vecField(out, "xa1", s_aggr1.x);
        try vecField(out, "xa2", s_aggr2.x);
        try out.writeAll("}\n");
    }

    // Family 4: Forged singular / dual-violating basis witnesses rejected by unchanged Banach verifier.
    for (corpus.singular_cases) |sc| {
        var m = try buildModel(g, sc.vars, sc.rows, false, 0.0);
        defer m.deinit();
        var sol = try ex.dual_simplex.solveLp(g, &m, .{ .tolerance = 1e-8, .dual_tolerance = 1e-8 }, null);
        defer sol.deinit();
        var rejected = true;
        if (sol.bounded_basis) |*bb| {
            if (bb.basis.len == sc.basis.len and bb.col_status.len == sc.col_status.len) {
                for (sc.basis, 0..) |b, k| bb.basis[k] = b;
                for (sc.col_status, 0..) |st_u, k| bb.col_status[k] = @enumFromInt(st_u);
                if (sol.lp.x.len == sc.x.len) @memcpy(sol.lp.x, sc.x);
                if (sol.lp.y.len == sc.y.len) @memcpy(sol.lp.y, sc.y);
                if (sol.lp.rc.len == sc.rc.len) @memcpy(sol.lp.rc, sc.rc);
                rejected = !(try sol.verify(&m, 1e-6));
            }
        }
        try out.print("{{\"tag\":\"S\",\"id\":{d},\"rej\":{}}}\n", .{ sc.id, rejected });
    }

    try out.flush();
}
