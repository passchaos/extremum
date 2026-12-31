//! Emitter for bench/fraction_v021.py.
//! Zero mathematical oracle logic lives in this program: it executes public
//! `extremum.barrier` APIs (`dense` and `sparse_ldl`, `hsd = .auto` and `.always`)
//! and emits binary64 bitstrings for independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v021");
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

fn buildModel(g: A, c: corpus.Case) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    m.objective_sense = if (c.maximize) .maximize else .minimize;
    m.objective_offset = c.offset;
    for (c.vars) |v| {
        _ = try m.addVar(v.lo, v.hi, v.cost);
    }
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(g);
    for (c.rows) |r| {
        terms.clearRetainingCapacity();
        for (r.terms) |t| try terms.append(g, .{ .variable = t.j, .coefficient = t.a });
        _ = try m.addConstraint(terms.items, r.lo, r.hi);
    }
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (c.q) |e| try q.append(g, .{ .row = e.i, .col = e.j, .value = e.a });
    try m.setQuadratic(q.items);
    for (c.cones) |cc| {
        if (cc.legacy) {
            try m.addSecondOrderCone(
                cc.coords[0].terms[0].j,
                cc.coords[1].terms[0].j,
                cc.coords[2].terms[0].j,
                cc.coords[0].terms[0].a,
            );
        }
    }
    m_owned = false;
    return m;
}

fn runCase(
    g: A,
    out: *W,
    m: *const ex.Model,
    cones: []const ex.barrier.ConicConstraint,
    c: corpus.Case,
    kkt_solver: ex.barrier.KktSolver,
    hsd_mode: ex.barrier.HsdMode,
    run_forgeries: bool,
) !void {
    const tol: f64 = 1e-8;
    var stats = ex.barrier.Stats{};
    var sol = ex.barrier.solveWithStats(g, m, .{
        .tolerance = tol,
        .conic_constraints = cones,
        .kkt_solver = kkt_solver,
        .hsd = hsd_mode,
    }, &stats) catch |err| {
        try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"kkt\":\"{s}\",\"hsd\":\"{s}\",\"error\":\"{s}\"}}\n", .{
            c.id, c.family, @tagName(kkt_solver), @tagName(hsd_mode), @errorName(err),
        });
        return;
    };
    defer sol.deinit();

    const verified = try sol.verify(m, cones, tol);
    try out.print("{{\"tag\":\"S\",\"id\":{d},\"family\":{d},\"kkt\":\"{s}\",\"hsd\":\"{s}\",\"status\":\"{s}\",\"verified\":{},\"it\":{d},\"sym\":{d},\"kkt_n\":{d},\"hsd_n\":{d}", .{
        c.id,
        c.family,
        @tagName(kkt_solver),
        @tagName(hsd_mode),
        @tagName(sol.status),
        verified,
        sol.iterations,
        stats.sparse_symbolic_analyses,
        stats.kkt_factorizations,
        stats.hsd_invocations,
    });
    try bitField(out, "obj", sol.objective);
    try bitField(out, "db", sol.dual_bound);
    try bitField(out, "sobj", sol.source_objective);
    try bitField(out, "sdb", sol.source_dual_bound);
    try bitField(out, "gap", sol.duality_gap);
    try bitField(out, "pres", sol.primal_residual);
    try bitField(out, "dres", sol.dual_residual);
    try vecField(out, "x", sol.x);

    switch (sol.status) {
        .optimal => {
            if (sol.certificate) |*bc| {
                try vecField(out, "y_rl", bc.y_row_lower);
                try vecField(out, "y_ru", bc.y_row_upper);
                try vecField(out, "z_l", bc.z_lower);
                try vecField(out, "z_u", bc.z_upper);
                try out.writeAll(",\"cd\":[");
                for (bc.cone_duals, 0..) |cd, ci| {
                    if (ci != 0) try out.writeByte(',');
                    try out.print("{{\"k\":{d},\"s\":", .{@intFromEnum(cd.kind)});
                    try vec(out, cd.s);
                    try out.writeByte('}');
                }
                try out.writeByte(']');
                try out.print(",\"exact_rat\":{}", .{bc.exact_rational_certified});
            }
        },
        .infeasible => {
            if (sol.infeasibility_certificate) |*ic| {
                try vecField(out, "y_rl", ic.y_row_lower);
                try vecField(out, "y_ru", ic.y_row_upper);
                try vecField(out, "z_l", ic.z_lower);
                try vecField(out, "z_u", ic.z_upper);
                try out.writeAll(",\"cd\":[");
                for (ic.cone_duals, 0..) |cd, ci| {
                    if (ci != 0) try out.writeByte(',');
                    try out.print("{{\"k\":{d},\"s\":", .{@intFromEnum(cd.kind)});
                    try vec(out, cd.s);
                    try out.writeByte('}');
                }
                try out.writeByte(']');
                try bitField(out, "sep", ic.certified_separator);
                try bitField(out, "rres", ic.max_ray_residual);
                try out.print(",\"exact_rat\":{}", .{ic.exact_rational_certified});
            }
        },
        .unbounded => {
            if (sol.unboundedness_certificate) |*uc| {
                try vecField(out, "d", uc.d);
                if (uc.witness_x) |wx| try vecField(out, "wx", wx);
                try bitField(out, "slope", uc.certified_slope);
                try bitField(out, "sslope", uc.source_slope);
                try bitField(out, "wviol", uc.max_witness_violation);
                try out.print(",\"exact_rat\":{}", .{uc.exact_rational_certified});
            }
        },
        else => {},
    }

    if (run_forgeries) {
        var r1 = false;
        var r2 = false;
        var r3 = false;
        switch (sol.status) {
            .optimal => {
                if (sol.certificate) |*bc| {
                    // 1. Upward 1-ULP dual bound tamper
                    const orig_db = bc.certified_dual_bound;
                    bc.certified_dual_bound = std.math.nextAfter(f64, orig_db, ex.model.inf);
                    r1 = !(try bc.verify(m, cones, tol));
                    bc.certified_dual_bound = orig_db;

                    // 2. Downward 1-ULP gap tamper (or 1-ULP cone dual head drop if cones present & gap==0)
                    const orig_gap = bc.certified_duality_gap;
                    if (orig_gap > 0.0) {
                        bc.certified_duality_gap = std.math.nextAfter(f64, orig_gap, -ex.model.inf);
                        r2 = !(try bc.verify(m, cones, tol));
                        bc.certified_duality_gap = orig_gap;
                    } else {
                        bc.certified_duality_gap = -std.math.floatTrueMin(f64);
                        r2 = !(try bc.verify(m, cones, tol));
                        bc.certified_duality_gap = orig_gap;
                    }

                    // 3. Public Solution.x 1-ULP tamper
                    if (sol.x.len > 0) {
                        const orig_x0 = sol.x[0];
                        sol.x[0] = std.math.nextAfter(f64, orig_x0, ex.model.inf);
                        r3 = !(try sol.verify(m, cones, tol));
                        sol.x[0] = orig_x0;
                    } else r3 = true;
                }
            },
            .infeasible => {
                if (sol.infeasibility_certificate) |*ic| {
                    // 1. Downward 1-ULP separator tamper (claiming strictly tighter separator)
                    const orig_sep = ic.certified_separator;
                    ic.certified_separator = std.math.nextAfter(f64, orig_sep, -ex.model.inf);
                    r1 = !(try ic.verify(m, cones));
                    ic.certified_separator = orig_sep;

                    // 2. Non-negativity / cone-dual 1-ULP tamper
                    if (ic.cone_duals.len > 0) {
                        const s = ic.cone_duals[0].s;
                        const o0 = s[0];
                        const o1 = s[1];
                        s[0] = -std.math.floatTrueMin(f64);
                        r2 = !(try ic.verify(m, cones));
                        s[0] = o0;
                        s[1] = o1;
                    } else if (ic.z_lower.len > 0) {
                        const o0 = ic.z_lower[0];
                        ic.z_lower[0] = -std.math.floatTrueMin(f64);
                        r2 = !(try ic.verify(m, cones));
                        ic.z_lower[0] = o0;
                    } else if (ic.y_row_lower.len > 0) {
                        const o0 = ic.y_row_lower[0];
                        ic.y_row_lower[0] = -std.math.floatTrueMin(f64);
                        r2 = !(try ic.verify(m, cones));
                        ic.y_row_lower[0] = o0;
                    }

                    // 3. Public Solution.dual_residual 1-ULP tamper
                    const orig_dr = sol.dual_residual;
                    sol.dual_residual = std.math.nextAfter(f64, orig_dr, -ex.model.inf);
                    r3 = !(try sol.verify(m, cones, tol));
                    sol.dual_residual = orig_dr;
                }
            },
            .unbounded => {
                if (sol.unboundedness_certificate) |*uc| {
                    // 1. Downward 1-ULP certified_slope tamper
                    const orig_slope = uc.certified_slope;
                    uc.certified_slope = std.math.nextAfter(f64, orig_slope, -ex.model.inf);
                    r1 = !(try uc.verify(m, cones, tol));
                    uc.certified_slope = orig_slope;

                    // 2. source_slope 1-ULP tamper
                    const orig_ss = uc.source_slope;
                    uc.source_slope = std.math.nextAfter(f64, orig_ss, ex.model.inf);
                    r2 = !(try uc.verify(m, cones, tol));
                    uc.source_slope = orig_ss;

                    // 3. Drop witness_x -> Solution.verify MUST reject .unbounded
                    const orig_wx = uc.witness_x;
                    uc.witness_x = null;
                    r3 = !(try sol.verify(m, cones, tol));
                    uc.witness_x = orig_wx;
                }
            },
            else => {},
        }
        try out.print(",\"forgeries\":[{},{},{}]", .{ r1, r2, r3 });
    }
    try out.writeAll("}\n");
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [16384]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    for (corpus.models) |c| {
        var m = try buildModel(g, c);
        defer m.deinit();

        var arena = std.heap.ArenaAllocator.init(g);
        defer arena.deinit();
        const a = arena.allocator();
        var cones: std.ArrayList(ex.barrier.ConicConstraint) = .empty;
        for (c.cones) |cc| {
            if (cc.legacy) continue;
            const coords = try a.alloc(ex.barrier.AffineExpr, cc.coords.len);
            for (cc.coords, coords) |co, *dest| {
                const ts = try a.alloc(ex.model.Term, co.terms.len);
                for (co.terms, ts) |t, *dt| dt.* = .{ .variable = t.j, .coefficient = t.a };
                dest.* = .{ .terms = ts, .offset = co.offset };
            }
            try cones.append(a, .{
                .kind = if (cc.kind == 0) .second_order else .rotated_second_order,
                .coords = coords,
            });
        }

        // Run sparse_ldl with .auto (with forgeries) and .dense with .always (cross-backend check).
        try runCase(g, out, &m, cones.items, c, .sparse_ldl, .auto, true);
        try runCase(g, out, &m, cones.items, c, .dense, .always, false);
        try out.flush();
    }
}
