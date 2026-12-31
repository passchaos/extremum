//! Emitter for bench/fraction_v022.py.
//! Zero mathematical oracle logic lives in this program: it executes public
//! `extremum.barrier` + `extremum.crossover` APIs and emits binary64 bitstrings
//! and canonical basis indices for independent Python `fractions.Fraction` verification.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases_v022");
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
    m_owned = false;
    return m;
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [32768]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    for (corpus.models) |c| {
        var m = try buildModel(g, c);
        defer m.deinit();

        const tol: f64 = if (c.vars.len >= 100) 1e-7 else 1e-8;
        const verify_tol: f64 = 100.0 * tol;
        var b_stats = ex.barrier.Stats{};
        var c_stats = ex.crossover.Stats{};

        var sol = ex.barrier.solveLpWithCrossover(
            g,
            &m,
            .{
                .tolerance = tol,
                .kkt_solver = .sparse_ldl,
                .hsd = .auto,
            },
            .{
                .tolerance = tol,
            },
            &b_stats,
            &c_stats,
        ) catch |err| {
            try out.print("{{\"tag\":\"E\",\"id\":{d},\"family\":{d},\"error\":\"{s}\"}}\n", .{
                c.id, c.family, @errorName(err),
            });
            try out.flush();
            continue;
        };
        defer sol.deinit();

        const cx_verified = try sol.verify(&m, verify_tol);
        const lp_verified = sol.lp.verify(if (sol.status == .optimal) verify_tol else tol);
        const can_verified = sol.lp.verifyCanonical(if (sol.status == .optimal) verify_tol else tol);

        try out.print("{{\"tag\":\"S\",\"id\":{d},\"family\":{d},\"status\":\"{s}\",\"cx_ver\":{},\"lp_ver\":{},\"can_ver\":{},\"cold\":{},\"sb\":{d},\"push\":{d},\"piv\":{d},\"lu\":{d},\"sym\":{d}", .{
            c.id,
            c.family,
            @tagName(sol.status),
            cx_verified,
            lp_verified,
            can_verified,
            c_stats.used_cold_fallback,
            c_stats.initial_superbasic,
            c_stats.primal_pushes,
            c_stats.primal_push_pivots + c_stats.dual_pushes + c_stats.cleanup_pivots,
            c_stats.lu_factorizations,
            b_stats.sparse_symbolic_analyses,
        });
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

        // Forgery checks on small/medium models (first 200 models)
        if (c.vars.len <= 64) {
            var r1 = false;
            var r2 = false;
            switch (sol.status) {
                .optimal => {
                    if (sol.basis_certificate) |*bc| {
                        // 1. Mark nonbasic as superbasic -> MUST reject
                        for (bc.column_class) |*cc| {
                            if (cc.* == .nonbasic_at_bound) {
                                cc.* = .superbasic;
                                r1 = !(try sol.verify(&m, verify_tol));
                                cc.* = .nonbasic_at_bound;
                                break;
                            }
                        }
                        if (!r1) {
                            // All columns basic (e.g. m=0): tamper source_objective instead
                            const orig = sol.source_objective;
                            sol.source_objective = std.math.nextAfter(f64, orig, ex.model.inf);
                            r1 = !(try sol.verify(&m, verify_tol));
                            sol.source_objective = orig;
                        }
                        // 2. Drop basis_certificate -> MUST reject
                        const saved = sol.basis_certificate;
                        sol.basis_certificate = null;
                        r2 = !(try sol.verify(&m, verify_tol));
                        sol.basis_certificate = saved;
                    }
                },
                .infeasible => {
                    // 1. Negate a positive Farkas multiplier -> MUST reject
                    if (sol.lp.proof.farkas.len > 0) {
                        const o0 = sol.lp.proof.farkas[0];
                        sol.lp.proof.farkas[0] = -1.0;
                        r1 = !(try sol.verify(&m, tol));
                        sol.lp.proof.farkas[0] = o0;
                    } else r1 = true;
                    // 2. Flip status -> MUST reject
                    sol.status = .optimal;
                    r2 = !(try sol.verify(&m, tol));
                    sol.status = .infeasible;
                },
                .unbounded => {
                    // 1. Flip a positive ray component negative -> MUST reject
                    if (sol.lp.proof.ray.len > 0) {
                        const o0 = sol.lp.proof.ray[0];
                        sol.lp.proof.ray[0] = -1.0;
                        r1 = !(try sol.verify(&m, tol));
                        sol.lp.proof.ray[0] = o0;
                    } else r1 = true;
                    // 2. Flip status -> MUST reject
                    sol.status = .infeasible;
                    r2 = !(try sol.verify(&m, tol));
                    sol.status = .unbounded;
                },
                else => {},
            }
            try out.print(",\"forgeries\":[{},{}]", .{ r1, r2 });
        }

        try out.writeAll("}\n");
        try out.flush();
    }
}
