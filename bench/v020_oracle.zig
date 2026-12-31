//! Emitter for fraction_v020.py. No mathematical oracle lives in this program:
//! it emits public binary64 fields; Python independently interprets their bits.
//! The same source also compiles against the frozen v0.1.9 public module.
const std = @import("std");
const ex = @import("extremum");
const corpus = @import("oracle_cases");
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
fn statsFields(out: *W, prefix: []const u8, stats: anytype) !void {
    inline for (std.meta.fields(@TypeOf(stats))) |f| {
        if (comptime !std.mem.endsWith(u8, f.name, "_ns")) {
            try out.print(",\"{s}_{s}\":{d}", .{ prefix, f.name, @field(stats, f.name) });
        }
    }
}
fn build(g: A, c: corpus.Case) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    m.objective_sense = if (c.maximize) .maximize else .minimize;
    m.objective_offset = c.offset;
    for (c.vars) |v| {
        switch (v.kind) {
            0 => _ = try m.addVar(v.lo, v.hi, v.cost),
            1 => _ = try m.addBinary(v.cost),
            else => _ = try m.addInteger(v.lo, v.hi, v.cost),
        }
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
        if (cc.legacy) try m.addSecondOrderCone(0, 1, 2, cc.coords[0].terms[0].a);
    }
    m_owned = false;
    return m;
}
fn runBarrier(g: A, out: *W, m: *const ex.Model, c: corpus.Case) !void {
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
        try cones.append(a, .{ .kind = if (cc.kind == 0) .second_order else .rotated_second_order, .coords = coords });
    }
    var sol = ex.barrier.solveWithStats(g, m, .{ .tolerance = 1e-8, .conic_constraints = cones.items }, null) catch |err| {
        try out.print("{{\"tag\":\"B\",\"id\":{d},\"error\":\"{s}\"}}\n", .{ c.id, @errorName(err) });
        return;
    };
    defer sol.deinit();
    try out.print("{{\"tag\":\"B\",\"id\":{d},\"status\":\"{s}\",\"iterations\":{d}", .{ c.id, @tagName(sol.status), sol.iterations });
    try vecField(out, "x", sol.x);
    try bitField(out, "obj", sol.objective);
    try bitField(out, "db", sol.dual_bound);
    try bitField(out, "gap", sol.duality_gap);
    try bitField(out, "pr", sol.primal_residual);
    try bitField(out, "dr", sol.dual_residual);
    try bitField(out, "source_obj", sol.source_objective);
    try bitField(out, "source_db", sol.source_dual_bound);
    if (sol.certificate) |*cp| {
        try vecField(out, "yl", cp.y_row_lower);
        try vecField(out, "yu", cp.y_row_upper);
        try vecField(out, "zl", cp.z_lower);
        try vecField(out, "zu", cp.z_upper);
        try out.writeAll(",\"s\":[");
        for (cp.cone_duals, 0..) |cd, j| {
            if (j != 0) try out.writeByte(',');
            try vec(out, cd.s);
        }
        try out.print("],\"verified\":{},\"rational_cones\":{}", .{ try sol.verify(m, cones.items, 1e-8), cp.exact_rational_certified });
        const old_db = cp.certified_dual_bound;
        const old_source_db = cp.source_dual_bound;
        cp.certified_dual_bound = std.math.nextAfter(f64, old_db, ex.model.inf);
        cp.source_dual_bound = if (m.objective_sense == .minimize) cp.certified_dual_bound else -cp.certified_dual_bound;
        const bound_rejected = !(try cp.verify(m, cones.items, 1e-8));
        cp.certified_dual_bound = old_db;
        cp.source_dual_bound = old_source_db;
        const old_gap = cp.certified_duality_gap;
        cp.certified_duality_gap = std.math.nextAfter(f64, old_gap, -ex.model.inf);
        const gap_rejected = !(try cp.verify(m, cones.items, 1e-8));
        cp.certified_duality_gap = old_gap;
        const old_x = sol.x[0];
        sol.x[0] = std.math.nextAfter(f64, old_x, ex.model.inf);
        const point_rejected = !(try sol.verify(m, cones.items, 1e-8));
        sol.x[0] = old_x;
        try out.print(",\"tamper_bound_rejected\":{},\"tamper_gap_rejected\":{},\"tamper_point_rejected\":{}", .{ bound_rejected, gap_rejected, point_rejected });
    }
    try out.writeAll("}\n");
}
fn runMilp(out: *W, m: *const ex.Model, c: corpus.Case, profile: usize, threads: usize) !void {
    var opts = ex.milp.Options{ .threads = threads, .max_nodes = 4000 };
    switch (profile) {
        1, 5 => {
            opts.exact_primal_heuristic = true;
            opts.exact_rc_fix = true;
            opts.exact_dual_bound = true;
        },
        2, 6 => {
            opts.exact_coeff_tighten = true;
            opts.exact_conflict_clique = true;
            opts.exact_implied_bounds = true;
        },
        3 => {
            opts.exact_mir = true;
            opts.exact_rc_fix = true;
            opts.branching = .reliability;
        },
        else => {},
    }
    if (@hasDecl(ex, "exact_lns")) {
        if (profile >= 4) opts.exact_rins_dins = true;
    }
    var sol = m.solveMilp(opts) catch |err| {
        try out.print("{{\"tag\":\"M\",\"id\":{d},\"profile\":{d},\"threads\":{d},\"error\":\"{s}\"}}\n", .{ c.id, profile, threads, @errorName(err) });
        return;
    };
    defer sol.deinit();
    try out.print("{{\"tag\":\"M\",\"id\":{d},\"profile\":{d},\"threads\":{d},\"status\":\"{s}\",\"nodes\":{d},\"cuts\":{d}", .{ c.id, profile, threads, @tagName(sol.status), sol.nodes, sol.cuts });
    try vecField(out, "x", sol.x);
    try bitField(out, "obj", sol.objective);
    try bitField(out, "db", sol.best_bound);
    try statsFields(out, "pre", sol.exact_presolve_stats);
    try statsFields(out, "ct", sol.exact_coeff_tighten_stats);
    try statsFields(out, "cg", sol.exact_conflict_stats);
    try statsFields(out, "ib", sol.exact_implied_bounds_stats);
    try statsFields(out, "heur", sol.exact_heuristic_stats);
    try statsFields(out, "mir", sol.exact_mir_stats);
    try statsFields(out, "rc", sol.exact_rc_fix_stats);
    try statsFields(out, "dual", sol.exact_dual_stats);
    if (@hasDecl(ex, "exact_lns")) {
        if (profile >= 4) try statsFields(out, "lns", sol.exact_lns_stats);
    }
    try out.writeAll("}\n");
}
fn runLns(g: A, out: *W, m: *const ex.Model, c: corpus.Case) !void {
    var lp = m.solveLp(.{}) catch |err| {
        try out.print("{{\"tag\":\"H\",\"id\":{d},\"mode\":-1,\"error\":\"{s}\"}}\n", .{ c.id, @errorName(err) });
        return;
    };
    defer lp.deinit();
    for (0..5) |mode| {
        var stats = ex.exact_lns.Stats{};
        var result = ex.exact_lns.search(g, m, m, &lp, c.inc, lp.x, .{
            .rins = mode == 0 or mode == 4,
            .dins = mode == 1 or mode == 4,
            .local_branching = mode == 2 or mode == 4,
            .guided_diving = mode == 3 or mode == 4,
            .rins_max_nodes = 12,
            .dins_max_nodes = 12,
            .local_branching_max_nodes = 12,
        }, &stats) catch |err| {
            try out.print("{{\"tag\":\"H\",\"id\":{d},\"mode\":{d},\"error\":\"{s}\"}}\n", .{ c.id, mode, @errorName(err) });
            continue;
        };
        defer if (result) |*r| r.deinit();
        try out.print("{{\"tag\":\"H\",\"id\":{d},\"mode\":{d},\"found\":{}", .{ c.id, mode, result != null });
        try statsFields(out, "lns", stats);
        if (result) |*r| {
            try vecField(out, "x", r.proof.x);
            try bitField(out, "obj", r.proof.objective);
            try out.print(",\"num\":\"{d}\",\"den\":\"{d}\",\"verified\":{},\"neighborhood\":\"{s}\",\"x_exact\":[", .{ r.proof.exact_objective.num, r.proof.exact_objective.den, try r.verify(m), @tagName(r.neighborhood) });
            for (r.proof.x_exact, 0..) |v, j| {
                if (j != 0) try out.writeByte(',');
                try out.print("[\"{d}\",\"{d}\"]", .{ v.num, v.den });
            }
            try out.writeByte(']');
        }
        try out.writeAll("}\n");
    }
    const bad = try g.dupe(f64, c.inc);
    defer g.free(bad);
    bad[0] = std.math.nextAfter(f64, m.variables.items[0].upper, ex.model.inf);
    var rejected = false;
    if (ex.exact_heuristic.certifyPrimalPoint(g, m, bad, .{}, null)) |p| {
        var proof = p;
        proof.deinit();
    } else |err| {
        if (err == error.OutOfMemory) return err;
        rejected = err == error.InvalidCandidate;
    }
    try out.print("{{\"tag\":\"T\",\"id\":{d},\"rejected\":{}", .{ c.id, rejected });
    try vecField(out, "x", bad);
    try out.writeAll("}\n");
}
pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [16384]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;
    for (corpus.models) |c| {
        var m = try build(g, c);
        defer m.deinit();
        if (c.kind == 0) {
            if (@hasDecl(ex, "barrier")) try runBarrier(g, out, &m, c);
        } else {
            const profiles: usize = if (@hasDecl(ex, "exact_lns")) 7 else 4;
            const thread_cases: usize = if (@hasDecl(ex, "exact_lns")) 2 else 1;
            for (0..profiles) |profile| {
                for (0..thread_cases) |t| try runMilp(out, &m, c, profile, if (t == 0) 1 else 4);
            }
            if (@hasDecl(ex, "exact_lns")) try runLns(g, out, &m, c);
        }
        try out.flush();
    }
}
