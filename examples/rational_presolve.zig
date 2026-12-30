//! Ordinary public consumer: imports only the `extremum` module.
const std = @import("std");
const ex = @import("extremum");
const rp = ex.rational_presolve;
const R = ex.rational_basis.Rational;

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;

    // 1. Checked exact-rational FBBT: integer inward ceil/floor + continuous outward binary64 enclosure.
    var m = ex.Model.init(a);
    defer m.deinit();
    const z = try m.addVar(0, 10, 1); // continuous: 5z in [1, 4] -> outward [fl_down(1/5), fl_up(4/5)]
    const x = try m.addInteger(-5, 10, -1); // integer: 3x in [2, 7] -> exact [1, 2]
    const y = try m.addBinary(-2); // binary: x + 2y >= 3 with x <= 2 -> exact y = 1
    _ = try m.addConstraint(&.{.{ .variable = z, .coefficient = 5 }}, 1, 4);
    _ = try m.addConstraint(&.{.{ .variable = x, .coefficient = 3 }}, 2, 7);
    _ = try m.addConstraint(&.{ .{ .variable = x, .coefficient = 1 }, .{ .variable = y, .coefficient = 2 } }, 3, ex.model.inf);

    var stats = rp.Stats{};
    var res = try rp.presolve(a, &m, .{}, &stats);
    defer res.deinit();
    try require(res.status == .tightened and try res.verify(&m));
    try require(res.tightened.variables.items[x].lower == 1 and res.tightened.variables.items[x].upper == 2);
    try require(res.tightened.variables.items[y].lower == 1 and res.tightened.variables.items[y].upper == 1);
    const one_fifth = try (try R.init(1, 5)).bounds();
    const four_fifths = try (try R.init(4, 5)).bounds();
    try require(res.tightened.variables.items[z].lower == one_fifth.lower and res.tightened.variables.items[z].lower < 0.2);
    try require(res.tightened.variables.items[z].upper == four_fifths.upper and res.tightened.variables.items[z].upper > 0.7999999999999999);

    // 2. Early exact rational infeasibility detection with replayable Farkas certificate.
    var inf_m = ex.Model.init(a);
    defer inf_m.deinit();
    _ = try inf_m.addInteger(0, 3, 1);
    _ = try inf_m.addInteger(0, 3, 1);
    _ = try inf_m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -ex.model.inf, 1);
    _ = try inf_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, 1, 1);
    var inf_res = try rp.presolve(a, &inf_m, .{}, &stats);
    defer inf_res.deinit();
    try require(inf_res.status == .infeasible and try inf_res.verify(&inf_m));
    try require(inf_res.farkas != null and try inf_res.farkas.?.verify(&inf_res.tightened));

    // 3. Opt-in MILP integration: exact_presolve + reliability branching + subtree node exact-GMI.
    var sub_m = ex.Model.init(a);
    defer sub_m.deinit();
    _ = try sub_m.addBinary(6); // b in {0, 1}
    _ = try sub_m.addInteger(0, 4, 0); // x0
    _ = try sub_m.addInteger(0, 6, -2); // x1
    _ = try sub_m.addConstraint(&.{ .{ .variable = 1, .coefficient = -14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -ex.model.inf, 1);
    _ = try sub_m.addConstraint(&.{ .{ .variable = 1, .coefficient = 14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -ex.model.inf, 15);
    var sol = try sub_m.solveMilp(.{
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
        .branching = .pseudocost,
        .exact_presolve = true,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 0,
        .exact_gmi_node_max_depth = 2,
        .exact_gmi_node_max_rounds = 3,
        .exact_dual_bound = true,
    });
    defer sol.deinit();
    try require(sol.status == .optimal and sol.objective == -2);
    try require(ex.milp.feasible(&sub_m, sol.x, 0, true));
    try require(sol.exact_gmi_stats.node_admitted > 0);

    std.debug.print(
        "PUBLIC rational-presolve PASS (extremum {s}): z_bounds=[{d:.17}, {d:.17}], fixed={d}, farkas_ok=true, subtree_milp_obj={d} (node_cuts={d})\n",
        .{ ex.version, res.tightened.variables.items[z].lower, res.tightened.variables.items[z].upper, res.fixed_variables, sol.objective, sol.exact_gmi_stats.node_admitted },
    );
}
