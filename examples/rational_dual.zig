//! Ordinary public consumer: imports only the `extremum` module.
const std = @import("std");
const ex = @import("extremum");
const rd = ex.rational_dual;
const R = ex.rational_basis.Rational;

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;

    // 1. Exact dual lower bound on a non-dyadic unbounded-upper-bound LP (min z s.t. 5z >= 1, z >= 0).
    var min_m = ex.Model.init(a);
    defer min_m.deinit();
    const z = try min_m.addVar(0, ex.model.inf, 1);
    _ = try min_m.addConstraint(&.{.{ .variable = z, .coefficient = 5 }}, 1, ex.model.inf);
    var min_lp = try min_m.solveLp(.{});
    defer min_lp.deinit();

    var stats = rd.Stats{};
    var min_cert = try rd.certifyLp(a, &min_m, &min_lp, .{}, &stats);
    defer min_cert.deinit();
    try require(try min_cert.verify(&min_m));
    try require(try min_cert.y[0].eql(try R.init(1, 5)));
    try require(min_cert.rc[0].isZero());
    try require(try min_cert.exact_bound.eql(try R.init(1, 5)));
    try require(min_cert.lower_bound < 0.2 and min_cert.source_bound == min_cert.lower_bound);

    // 2. Maximize sense: outward upper bound on source max objective (max x s.t. 3x <= 1, x >= 0).
    var max_m = try ex.mps.parseLp(a,
        \\Maximize
        \\ obj: x
        \\Subject To
        \\ c1: 3 x <= 1
        \\Bounds
        \\ x >= 0
        \\End
    );
    defer max_m.deinit();
    var max_lp = try max_m.solveLp(.{});
    defer max_lp.deinit();
    var max_cert = try rd.certifyLp(a, &max_m, &max_lp, .{}, &stats);
    defer max_cert.deinit();
    try require(try max_cert.verify(&max_m));
    try require(try max_cert.exact_bound.eql(try R.init(-1, 3)));
    try require(try max_cert.source_exact_bound.eql(try R.init(1, 3)));
    try require(max_cert.source_bound > 1.0 / 3.0 or max_cert.source_bound >= 0.3333333333333333);

    // 3. Exact rational Farkas infeasibility certificate (equality contradiction on free vars).
    var inf_m = ex.Model.init(a);
    defer inf_m.deinit();
    const u = try inf_m.addVar(-ex.model.inf, ex.model.inf, 0);
    const v = try inf_m.addVar(-ex.model.inf, ex.model.inf, 0);
    _ = try inf_m.addConstraint(&.{ .{ .variable = u, .coefficient = 9 }, .{ .variable = v, .coefficient = 3 } }, 1, 1);
    _ = try inf_m.addConstraint(&.{ .{ .variable = u, .coefficient = 3 }, .{ .variable = v, .coefficient = 1 } }, 1, 1);
    var farkas = try rd.certifyFarkas(a, &inf_m, &.{ try R.init(1, 9), try R.init(-1, 3) }, .{}, &stats);
    defer farkas.deinit();
    try require(try farkas.verify(&inf_m));
    try require(farkas.combined[0].isZero() and farkas.combined[1].isZero());
    try require(try farkas.contradiction.eql(try R.init(-2, 9)));

    // 4. Opt-in MILP exact_dual_bound + multi-round root exact_gmi recovery.
    var milp_m = ex.Model.init(a);
    defer milp_m.deinit();
    _ = try milp_m.addBinary(-2);
    _ = try milp_m.addBinary(1);
    _ = try milp_m.addVar(0, ex.model.inf, 11);
    _ = try milp_m.addConstraint(&.{ .{ .variable = 2, .coefficient = 5 }, .{ .variable = 0, .coefficient = 1 } }, 1, 1);
    _ = try milp_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = -2 } }, -ex.model.inf, 1);
    var sol = try milp_m.solveMilp(.{ .cuts = false, .exact_dual_bound = true, .pump_iterations = 0 });
    defer sol.deinit();
    try require(sol.status == .optimal and sol.objective == -1);
    try require(ex.milp.feasible(&milp_m, sol.x, 0, true));
    try require(sol.exact_dual_stats.dual_certified > 0);

    std.debug.print(
        "PUBLIC rational-dual PASS (extremum {s}): min 1/5 lower={d:.17}, max 1/3 upper={d:.17}, farkas={d}/{d}, milp_obj={d}\n",
        .{ ex.version, min_cert.source_bound, max_cert.source_bound, farkas.contradiction.num, farkas.contradiction.den, sol.objective },
    );
}
