//! Emitter for bench/fraction_v023.py.
//! Zero mathematical oracle logic lives in this program: it executes public
//! `extremum.dual_simplex`, `extremum.crossover`, and `extremum.milp` APIs and emits
//! binary64 bitstrings and basis indices for independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v023");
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

fn buildLpModel(g: A, vars: []const corpus.VarSpec, rows: []const corpus.RowSpec, maximize: bool, offset: f64) !ex.Model {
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

fn emitDualSolution(
    g: A,
    out: *W,
    id: usize,
    family: usize,
    step: usize,
    m: *const ex.Model,
    sol: *ex.dual_simplex.Solution,
    tol: f64,
    do_forgeries: bool,
) !void {
    const verify_tol: f64 = 100.0 * tol;
    const ds_ver = try sol.verify(m, if (sol.status == .optimal) verify_tol else tol);
    const lp_ver = sol.lp.verify(if (sol.status == .optimal) verify_tol else tol);
    const can_ver = sol.lp.verifyCanonical(if (sol.status == .optimal) verify_tol else tol);

    try out.print(
        "{{\"tag\":\"L\",\"id\":{d},\"family\":{d},\"step\":{d},\"status\":\"{s}\",\"ds_ver\":{},\"lp_ver\":{},\"can_ver\":{},\"cold\":{},\"ws\":{d},\"wdf\":{d},\"p1\":{d},\"p2\":{d},\"bfrt\":{d},\"dse\":{d},\"lu\":{d}",
        .{
            id,
            family,
            step,
            @tagName(sol.status),
            ds_ver,
            lp_ver,
            can_ver,
            sol.stats.used_cold_fallback,
            sol.stats.warm_starts,
            sol.stats.warm_dual_feasible,
            sol.stats.phase1_pivots,
            sol.stats.phase2_pivots,
            sol.stats.bfrt_flips,
            sol.stats.dse_updates,
            sol.stats.lu_factorizations,
        },
    );
    try out.print(",\"wbf\":{d}", .{sol.stats.warm_basis_fallbacks});
    try bitField(out, "obj", sol.objective);
    try bitField(out, "sobj", sol.source_objective);
    try vecField(out, "x", sol.lp.x);
    try vecField(out, "y", sol.lp.y);
    try vecField(out, "rc", sol.lp.rc);
    try out.print(",\"can_n\":{d},\"can_m\":{d}", .{ sol.lp.canonical.n, sol.lp.canonical.m });
    try vecField(out, "px", sol.lp.proof.x);
    try vecField(out, "py", sol.lp.proof.y);

    switch (sol.status) {
        .optimal => {
            if (sol.basis_certificate) |*bc| {
                try usizeVecField(out, "basis", bc.basis);
                try bitField(out, "bres", bc.max_basis_residual);
                try bitField(out, "mpiv", bc.min_lu_pivot);
                var n_sb: usize = 0;
                for (bc.column_class) |cc| if (cc == .superbasic) {
                    n_sb += 1;
                };
                try out.print(",\"rem_sb\":{d}", .{n_sb});
            }
            if (sol.bounded_basis) |*bb| {
                try usizeVecField(out, "bb_basis", bb.basis);
                try statusVecField(out, "bb_status", bb.col_status);
            }
        },
        .infeasible => {
            try vecField(out, "farkas", sol.lp.proof.farkas);
        },
        .unbounded => {
            const orig_ray = try sol.lp.canonical.reconstruct(g, sol.lp.proof.ray, true);
            defer g.free(orig_ray);
            try vecField(out, "ray", orig_ray);
            try vecField(out, "pray", sol.lp.proof.ray);
        },
        else => {},
    }

    if (do_forgeries) {
        const neg_zero: f64 = @bitCast(@as(u64, 0x8000_0000_0000_0000));
        var r1 = false;
        var r2 = false;
        var r3 = false;
        var r4 = false;
        var r5 = false;
        var r6 = false;
        var r7 = false;
        var r8 = false;
        switch (sol.status) {
            .optimal => {
                // Forgery 1: tamper canonical.b[0] (or source_objective if can_m == 0)
                if (sol.lp.canonical.b.len > 0) {
                    const ob = sol.lp.canonical.b[0];
                    sol.lp.canonical.b[0] = ob + 1.0;
                    r1 = !(try sol.verify(m, verify_tol));
                    sol.lp.canonical.b[0] = ob;
                } else {
                    const os = sol.source_objective;
                    sol.source_objective = std.math.nextAfter(f64, os, ex.model.inf);
                    r1 = !(try sol.verify(m, verify_tol));
                    sol.source_objective = os;
                }
                // Forgery 2: drop basis_certificate
                const saved_bc = sol.basis_certificate;
                sol.basis_certificate = null;
                r2 = !(try sol.verify(m, verify_tol));
                sol.basis_certificate = saved_bc;
                // Forgery 3: drop bounded_basis
                const saved_bb = sol.bounded_basis;
                sol.bounded_basis = null;
                r3 = !(try sol.verify(m, verify_tol));
                sol.bounded_basis = saved_bb;
                // Forgery 4: tamper lp.proof.basis (-999999 or null)
                if (sol.lp.proof.basis) |*pb| {
                    if (pb.basic.len > 0) {
                        const ob0 = pb.basic[0];
                        pb.basic[0] = -999999;
                        r4 = !(try sol.verify(m, verify_tol));
                        pb.basic[0] = ob0;
                    } else {
                        const saved_pb = sol.lp.proof.basis;
                        sol.lp.proof.basis = null;
                        r4 = !(try sol.verify(m, verify_tol));
                        sol.lp.proof.basis = saved_pb;
                    }
                }
                // Forgery 5: inject -0.0 into source_objective (if zero) or lp.proof.x/y/rc
                if (sol.source_objective == 0.0) {
                    sol.source_objective = neg_zero;
                    r5 = !(try sol.verify(m, verify_tol));
                    sol.source_objective = 0.0;
                } else if (sol.lp.proof.x.len > 0) {
                    const ox0 = sol.lp.proof.x[0];
                    sol.lp.proof.x[0] = neg_zero;
                    r5 = !(try sol.verify(m, verify_tol));
                    sol.lp.proof.x[0] = ox0;
                } else if (sol.lp.proof.y.len > 0) {
                    const oy0 = sol.lp.proof.y[0];
                    sol.lp.proof.y[0] = neg_zero;
                    r5 = !(try sol.verify(m, verify_tol));
                    sol.lp.proof.y[0] = oy0;
                } else {
                    sol.objective = neg_zero;
                    r5 = !(try sol.verify(m, verify_tol));
                    sol.objective = sol.lp.objective;
                }
                // Forgery 6: flip nonbasic bounded-basis status (or tamper lp.rc if none)
                if (sol.bounded_basis) |*bb| {
                    var flipped = false;
                    for (bb.col_status, 0..) |st, idx| {
                        if (st != .basic) {
                            bb.col_status[idx] = switch (st) {
                                .at_lower => .at_upper,
                                .at_upper => .at_lower,
                                .fixed => .at_lower,
                                .free_zero => .at_lower,
                                .basic => unreachable,
                            };
                            r6 = !(try sol.verify(m, verify_tol));
                            bb.col_status[idx] = st;
                            flipped = true;
                            break;
                        }
                    }
                    if (!flipped) {
                        const os = sol.objective;
                        sol.objective = std.math.nextAfter(f64, os, ex.model.inf);
                        r6 = !(try sol.verify(m, verify_tol));
                        sol.objective = os;
                    }
                }
                // Forgery 7: inject forged tableau/nonbasic into lp.proof.basis (V2-2)
                if (sol.lp.proof.basis) |*pb| {
                    var bogus_tab = [_]f64{999.0};
                    var bogus_nb = [_]i64{-999999};
                    pb.tableau = &bogus_tab;
                    const rej_tab = !(try sol.verify(m, verify_tol));
                    pb.tableau = &.{};
                    pb.nonbasic = &bogus_nb;
                    const rej_nb = !(try sol.verify(m, verify_tol));
                    pb.nonbasic = &.{};
                    r7 = rej_tab and rej_nb;
                }
                // Forgery 8: inject unused proof.farkas / proof.ray & -0.0 max_basis_residual (V2-1)
                {
                    var nan_slice = [_]f64{std.math.nan(f64)};
                    sol.lp.proof.farkas = &nan_slice;
                    const rej_f = !(try sol.verify(m, verify_tol));
                    sol.lp.proof.farkas = &.{};
                    sol.lp.proof.ray = &nan_slice;
                    const rej_r = !(try sol.verify(m, verify_tol));
                    sol.lp.proof.ray = &.{};
                    var rej_res = true;
                    if (sol.basis_certificate) |*bc| {
                        const saved_res = bc.max_basis_residual;
                        bc.max_basis_residual = neg_zero;
                        rej_res = !(try sol.verify(m, verify_tol));
                        bc.max_basis_residual = saved_res;
                    }
                    r8 = rej_f and rej_r and rej_res;
                }
            },
            .infeasible => {
                if (sol.lp.proof.farkas.len > 0) {
                    const o0 = sol.lp.proof.farkas[0];
                    sol.lp.proof.farkas[0] = -1.0;
                    r1 = !(try sol.verify(m, tol));
                    sol.lp.proof.farkas[0] = o0;
                } else r1 = true;
                sol.status = .optimal;
                r2 = !(try sol.verify(m, tol));
                sol.status = .infeasible;
                if (sol.lp.canonical.b.len > 0) {
                    const ob = sol.lp.canonical.b[0];
                    sol.lp.canonical.b[0] = ob + 1.0;
                    r3 = !(try sol.verify(m, tol));
                    sol.lp.canonical.b[0] = ob;
                } else r3 = true;
                // Forgery 4: attach invalid non-null proof.basis to infeasible solution
                sol.lp.proof.basis = .{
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
                r4 = !(try sol.verify(m, tol));
                sol.lp.proof.basis = null;
                // Forgery 5: -0.0 in objective
                const oo = sol.objective;
                sol.objective = neg_zero;
                r5 = !(try sol.verify(m, tol));
                sol.objective = oo;
                // Forgery 6: -0.0 in farkas
                if (sol.lp.proof.farkas.len > 0) {
                    const of0 = sol.lp.proof.farkas[0];
                    sol.lp.proof.farkas[0] = neg_zero;
                    r6 = !(try sol.verify(m, tol));
                    sol.lp.proof.farkas[0] = of0;
                } else r6 = true;
                // Forgery 7: NaN/garbage in proof.rc or proof.y on infeasible (V2-1)
                if (sol.lp.proof.rc.len > 0) {
                    const orc = sol.lp.proof.rc[0];
                    sol.lp.proof.rc[0] = std.math.nan(f64);
                    r7 = !(try sol.verify(m, tol));
                    sol.lp.proof.rc[0] = orc;
                } else if (sol.lp.proof.y.len > 0) {
                    const oy = sol.lp.proof.y[0];
                    sol.lp.proof.y[0] = std.math.nan(f64);
                    r7 = !(try sol.verify(m, tol));
                    sol.lp.proof.y[0] = oy;
                } else r7 = true;
                // Forgery 8: unused proof.ray non-empty on infeasible (V2-1)
                {
                    var nan_slice = [_]f64{std.math.nan(f64)};
                    sol.lp.proof.ray = &nan_slice;
                    r8 = !(try sol.verify(m, tol));
                    sol.lp.proof.ray = &.{};
                }
            },
            .unbounded => {
                if (sol.lp.proof.ray.len > 0) {
                    const o0 = sol.lp.proof.ray[0];
                    sol.lp.proof.ray[0] = -1.0;
                    r1 = !(try sol.verify(m, tol));
                    sol.lp.proof.ray[0] = o0;
                } else r1 = true;
                sol.status = .infeasible;
                r2 = !(try sol.verify(m, tol));
                sol.status = .unbounded;
                const os = sol.source_objective;
                sol.source_objective = std.math.nextAfter(f64, os, ex.model.inf);
                r3 = !(try sol.verify(m, tol));
                sol.source_objective = os;
                // Forgery 4: attach non-null proof.basis to unbounded solution
                sol.lp.proof.basis = .{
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
                r4 = !(try sol.verify(m, tol));
                sol.lp.proof.basis = null;
                // Forgery 5: -0.0 in objective
                const oo = sol.objective;
                sol.objective = neg_zero;
                r5 = !(try sol.verify(m, tol));
                sol.objective = oo;
                // Forgery 6: -0.0 in ray
                if (sol.lp.proof.ray.len > 0) {
                    const or0 = sol.lp.proof.ray[0];
                    sol.lp.proof.ray[0] = neg_zero;
                    r6 = !(try sol.verify(m, tol));
                    sol.lp.proof.ray[0] = or0;
                } else r6 = true;
                // Forgery 7: NaN/garbage in proof.rc or proof.y on unbounded (V2-1)
                if (sol.lp.proof.rc.len > 0) {
                    const orc = sol.lp.proof.rc[0];
                    sol.lp.proof.rc[0] = std.math.nan(f64);
                    r7 = !(try sol.verify(m, tol));
                    sol.lp.proof.rc[0] = orc;
                } else r7 = true;
                // Forgery 8: unused proof.farkas non-empty on unbounded (V2-1)
                {
                    var nan_slice = [_]f64{std.math.nan(f64)};
                    sol.lp.proof.farkas = &nan_slice;
                    r8 = !(try sol.verify(m, tol));
                    sol.lp.proof.farkas = &.{};
                }
            },
            else => {},
        }
        try out.print(",\"forgeries\":[{},{},{},{},{},{},{},{}]", .{ r1, r2, r3, r4, r5, r6, r7, r8 });
    }
    try out.writeAll("}\n");
    try out.flush();
}

/// Constructs attacks from public, dimension-matched solutions. This is witness
/// construction only: the independent mathematical rank/dual oracle remains Python.
fn emitAlgebraAudit(g: A, out: *W, a: corpus.AdversarialCase) !void {
    const ds = ex.dual_simplex;
    var m = try buildLpModel(g, a.vars, a.rows, false, 0.0);
    defer m.deinit();
    const n = a.vars.len;
    const rows = a.rows.len;

    if (a.kind != 0) {
        const b_cols = try g.alloc(usize, rows);
        defer g.free(b_cols);
        for (b_cols, 0..) |*c, k| c.* = k;
        const b_status = try g.alloc(ds.VarStatus, n + rows);
        defer g.free(b_status);
        for (b_status, 0..) |*st, k| st.* = if (k < rows) .basic else if (k < n) .at_lower else .at_upper;
        const wb = ds.BoundedBasis{ .allocator = g, .n = n, .m = rows, .basis = b_cols, .col_status = b_status };
        var sol = try ds.reoptimizeFromBasis(g, &m, .{ .bounded_basis = &wb }, .{ .tolerance = 1e-8 }, null);
        defer sol.deinit();
        try emitDualSolution(g, out, a.id, 10, 0, &m, &sol, 1e-8, false);
        return;
    }

    // A simple diagonal model provides all correctly-owned public proof slices.
    // Variable bounds and row dimensions match the attack, including canonical box rows.
    var tmpl = ex.Model.init(g);
    defer tmpl.deinit();
    for (a.vars, 0..) |v, j| _ = try tmpl.addVar(v.lo, v.hi, if (j < rows) -1.0 else 0.0);
    for (0..rows) |i| _ = try tmpl.addConstraint(&.{.{ .variable = i, .coefficient = 1.0 }}, -ex.model.inf, a.x[i]);
    var sol = try ds.solveLp(g, &tmpl, .{}, null);
    defer sol.deinit();
    if (sol.status != .optimal) return error.BadAuditTemplate;

    var new_source = try m.clone(g);
    var source_owned = true;
    defer if (source_owned) new_source.deinit();
    var new_can = try m.canonical();
    var can_owned = true;
    defer if (can_owned) new_can.deinit();
    if (new_can.n != sol.lp.canonical.n or new_can.m != sol.lp.canonical.m) return error.BadAuditDimensions;
    sol.lp.source.deinit();
    sol.lp.source = new_source;
    source_owned = false;
    sol.lp.canonical.deinit();
    sol.lp.canonical = new_can;
    can_owned = false;

    @memcpy(sol.lp.x, a.x);
    @memcpy(sol.lp.proof.x, a.x);
    @memcpy(sol.lp.y, a.y);
    @memset(sol.lp.proof.y, 0.0);
    @memcpy(sol.lp.proof.y[0..rows], a.y);
    var obj = ex.certificate.Sum{};
    for (a.vars, a.x) |v, x| obj.add(v.cost, x);
    const objective = obj.value() orelse return error.BadAuditObjective;
    sol.lp.objective = if (objective == 0.0) 0.0 else objective;
    sol.lp.proof.objective = sol.lp.objective;
    sol.objective = sol.lp.objective;
    sol.source_objective = sol.lp.objective;
    for (0..n) |j| {
        var rc = ex.certificate.Sum{};
        rc.add(a.vars[j].cost, 1.0);
        for (a.rows, a.y) |r, y| {
            for (r.terms) |t| if (t.j == j) rc.add(-y, t.a);
        }
        const value = rc.value() orelse return error.BadAuditReducedCost;
        sol.lp.rc[j] = if (value == 0.0) 0.0 else value;
        sol.lp.proof.rc[j] = sol.lp.rc[j];
    }

    const bc = &sol.basis_certificate.?;
    const bb = &sol.bounded_basis.?;
    const pb = &sol.lp.proof.basis.?;
    @memset(bc.column_class, .nonbasic_at_bound);
    for (0..rows) |k| {
        bc.basis[k] = k;
        bc.column_class[k] = .basic;
        bb.basis[k] = k;
        pb.basic[k] = @intCast(k);
    }
    for (rows..bc.basis.len) |k| {
        bc.basis[k] = n + k;
        bc.column_class[n + k] = .basic;
        pb.basic[k] = @intCast(n + k);
    }
    for (bb.col_status, 0..) |*st, k| st.* = if (k < rows) .basic else if (k < n) .at_lower else .at_upper;
    bc.max_basis_residual = 0.0;
    // Benign lower pivot claim: rejects cannot be caused by inflated pivot metadata.
    bc.min_lu_pivot = std.math.ldexp(@as(f64, 1.0), -1000);
    pb.signature = ex.simplex.signature(sol.lp.canonical.problem());
    @memcpy(pb.rhs, sol.lp.canonical.b);
    @memset(pb.row_sign, 1.0);

    try out.print("{{\"tag\":\"A\",\"id\":{d},\"name\":\"{s}\",\"lp_ok\":[", .{ a.id, a.name });
    for (a.tols, 0..) |tol, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("{}", .{sol.lp.verify(tol)});
    }
    try out.writeAll("],\"rejected\":[");
    for (a.tols, 0..) |tol, k| {
        if (k != 0) try out.writeByte(',');
        try out.print("{}", .{!(try sol.verify(&m, tol))});
    }
    try out.writeByte(']');
    try usizeVecField(out, "basis", bb.basis);
    try vecField(out, "x", sol.lp.x);
    try vecField(out, "y", sol.lp.y);
    try vecField(out, "rc", sol.lp.rc);
    try out.writeAll("}\n");
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [32768]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Cold LP cases (Families 0..6)
    for (corpus.cold_cases) |c| {
        var m = try buildLpModel(g, c.vars, c.rows, c.maximize, c.offset);
        defer m.deinit();
        const tol: f64 = if (c.vars.len >= 100) 1e-7 else 1e-8;
        var sol = ex.dual_simplex.solveLp(g, &m, .{ .tolerance = tol, .dual_tolerance = tol }, null) catch |err| {
            try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"{s}\"}}\n", .{ c.id, c.family, @errorName(err) });
            try out.flush();
            continue;
        };
        defer sol.deinit();
        try emitDualSolution(g, out, c.id, c.family, 0, &m, &sol, tol, c.vars.len <= 64);
    }

    // Separate exact audit attacks and live singular/extreme-scale warm basis admissions.
    for (corpus.adversaries) |a| {
        emitAlgebraAudit(g, out, a) catch |err| {
            try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":10,\"error\":\"algebra:{s}\"}}\n", .{ a.id, @errorName(err) });
            try out.flush();
        };
    }

    // 2. Warm-Start Re-Optimization cases (Families 7 & 8: multi-step bound branching + multi-cut appending)
    for (corpus.warm_cases) |wc| {
        var base = try buildLpModel(g, wc.vars, wc.rows, wc.maximize, wc.offset);
        defer base.deinit();
        const tol: f64 = if (wc.vars.len >= 100) 1e-7 else 1e-8;

        // Solve root via crossover (when wc.from_crossover) OR dual_simplex!
        var root_cx: ?ex.crossover.Solution = null;
        defer if (root_cx) |*s| s.deinit();
        var root_ds: ?ex.dual_simplex.Solution = null;
        defer if (root_ds) |*s| s.deinit();

        if (wc.from_crossover) {
            root_cx = ex.crossover.solveLpWithCrossover(
                g,
                &base,
                .{ .tolerance = tol, .kkt_solver = .sparse_ldl, .hsd = .off },
                .{ .tolerance = tol },
                null,
                null,
            ) catch |err| {
                try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"root_cx:{s}\"}}\n", .{ wc.id, wc.family, @errorName(err) });
                try out.flush();
                continue;
            };
        } else {
            root_ds = ex.dual_simplex.solveLp(g, &base, .{ .tolerance = tol, .dual_tolerance = tol }, null) catch |err| {
                try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"root_ds:{s}\"}}\n", .{ wc.id, wc.family, @errorName(err) });
                try out.flush();
                continue;
            };
        }

        // Step 1 warm reoptimization from root basis!
        var bcs1: std.ArrayList(ex.dual_simplex.BoundChange) = .empty;
        defer bcs1.deinit(g);
        for (wc.step1_bounds) |b| try bcs1.append(g, .{
            .variable = b.j,
            .lower = if (b.has_lo) b.lo else null,
            .upper = if (b.has_hi) b.hi else null,
        });
        var cut_terms1: std.ArrayList([]ex.model.Term) = .empty;
        defer {
            for (cut_terms1.items) |ts| g.free(ts);
            cut_terms1.deinit(g);
        }
        var cuts1: std.ArrayList(ex.dual_simplex.CutRow) = .empty;
        defer cuts1.deinit(g);
        for (wc.step1_cuts) |cr| {
            const ts = try g.alloc(ex.model.Term, cr.terms.len);
            errdefer g.free(ts);
            for (cr.terms, 0..) |t, k| ts[k] = .{ .variable = t.j, .coefficient = t.a };
            try cut_terms1.append(g, ts);
            try cuts1.append(g, .{ .terms = ts, .lower = cr.lo, .upper = cr.hi });
        }

        const ws1: ex.dual_simplex.WarmStart = if (wc.from_crossover)
            .{ .basis_certificate = .{ .parent_model = &base, .certificate = &root_cx.?.basis_certificate.? } }
        else
            .{ .dual_solution = &root_ds.? };

        var sol1 = ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
            g,
            &base,
            ws1,
            bcs1.items,
            cuts1.items,
            .{ .tolerance = tol, .dual_tolerance = tol },
            null,
        ) catch |err| {
            try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"step1:{s}\"}}\n", .{ wc.id, wc.family, @errorName(err) });
            try out.flush();
            continue;
        };
        defer sol1.deinit();

        const root_obj = if (wc.from_crossover) root_cx.?.objective else root_ds.?.objective;
        try out.print("{{\"tag\":\"R\",\"id\":{d},\"family\":{d},\"from_cx\":{}", .{ wc.id, wc.family, wc.from_crossover });
        try bitField(out, "root_obj", root_obj);
        try out.writeAll("}\n");
        try out.flush();

        try emitDualSolution(g, out, wc.id, wc.family, 1, &sol1.lp.source, &sol1, tol, wc.vars.len <= 64);

        // Optional Step 2 chained warm reoptimization from Step 1 `dual_simplex.Solution`!
        if (wc.has_step2 and sol1.status == .optimal) {
            var bcs2: std.ArrayList(ex.dual_simplex.BoundChange) = .empty;
            defer bcs2.deinit(g);
            for (wc.step2_bounds) |b| try bcs2.append(g, .{
                .variable = b.j,
                .lower = if (b.has_lo) b.lo else null,
                .upper = if (b.has_hi) b.hi else null,
            });
            var cut_terms2: std.ArrayList([]ex.model.Term) = .empty;
            defer {
                for (cut_terms2.items) |ts| g.free(ts);
                cut_terms2.deinit(g);
            }
            var cuts2: std.ArrayList(ex.dual_simplex.CutRow) = .empty;
            defer cuts2.deinit(g);
            for (wc.step2_cuts) |cr| {
                const ts = try g.alloc(ex.model.Term, cr.terms.len);
                errdefer g.free(ts);
                for (cr.terms, 0..) |t, k| ts[k] = .{ .variable = t.j, .coefficient = t.a };
                try cut_terms2.append(g, ts);
                try cuts2.append(g, .{ .terms = ts, .lower = cr.lo, .upper = cr.hi });
            }

            var sol2 = ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
                g,
                &sol1.lp.source,
                .{ .dual_solution = &sol1 },
                bcs2.items,
                cuts2.items,
                .{ .tolerance = tol, .dual_tolerance = tol },
                null,
            ) catch |err| {
                try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"step2:{s}\"}}\n", .{ wc.id, wc.family, @errorName(err) });
                try out.flush();
                continue;
            };
            defer sol2.deinit();
            try emitDualSolution(g, out, wc.id, wc.family, 2, &sol2.lp.source, &sol2, tol, wc.vars.len <= 64);
        }
    }

    // 3. Opt-in MILP cases (Family 9: baseline vs opt-in barrier+crossover root + warm dual nodes + threads=2 parity)
    for (corpus.milp_cases) |mc| {
        var m = try buildLpModel(g, mc.vars, mc.rows, mc.maximize, mc.offset);
        defer m.deinit();

        var base_sol = try m.solveMilp(.{ .cuts = false, .branching = .pseudocost });
        defer base_sol.deinit();

        var opt1 = try m.solveMilp(.{
            .cuts = false,
            .branching = .pseudocost,
            .use_barrier_crossover_root = true,
            .use_sparse_dual_reopt = true,
            .exact_cover = mc.use_exact_cuts,
            .exact_mir = mc.use_exact_cuts,
            .exact_dual_bound = true,
            .threads = 1,
        });
        defer opt1.deinit();

        var opt2 = try m.solveMilp(.{
            .cuts = false,
            .branching = .pseudocost,
            .use_barrier_crossover_root = true,
            .use_sparse_dual_reopt = true,
            .exact_cover = mc.use_exact_cuts,
            .exact_mir = mc.use_exact_cuts,
            .exact_dual_bound = true,
            .threads = 2,
        });
        defer opt2.deinit();

        const parity_ok = (opt1.status == opt2.status) and
            (opt1.nodes == opt2.nodes) and
            (@as(u64, @bitCast(opt1.objective)) == @as(u64, @bitCast(opt2.objective)));

        try out.print(
            "{{\"tag\":\"M\",\"id\":{d},\"family\":{d},\"base_status\":\"{s}\",\"opt_status\":\"{s}\",\"parity\":{},\"nodes\":{d},\"warm\":{d},\"wdf\":{d},\"cx_cert\":{d}",
            .{
                mc.id,
                mc.family,
                @tagName(base_sol.status),
                @tagName(opt1.status),
                parity_ok,
                opt1.nodes,
                opt1.dual_reopt_stats.warm_starts,
                opt1.dual_reopt_stats.warm_dual_feasible,
                opt1.barrier_root_stats.certified,
            },
        );
        try bitField(out, "base_obj", base_sol.objective);
        try bitField(out, "opt_obj", opt1.objective);
        try bitField(out, "best_bound", opt1.best_bound);
        try vecField(out, "x", opt1.x);
        try out.writeAll("}\n");
        try out.flush();
    }
}
