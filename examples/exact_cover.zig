//! Ordinary public consumer: imports only the `extremum` module.
const std = @import("std");
const ex = @import("extremum");
const ec = ex.exact_cover;
const rp = ex.rational_presolve;

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;

    // 1. Checked exact-rational 0-1 knapsack cover cut + sequential lifting:
    //    5*x0 + 5*x1 + 5*x2 + 9*x3 + 12*x4 <= 12
    //    Minimal cover C = {0, 1, 2} (base cut x0 + x1 + x2 <= 2) lifts sequentially
    //    to x0 + x1 + x2 + 2*x3 + 2*x4 <= 2, closing the MILP gap at the root node!
    var m = ex.Model.init(a);
    defer m.deinit();
    const costs = [_]f64{ -4, -4, -4, -6, -7 };
    for (costs) |c| _ = try m.addBinary(c);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 5 },
        .{ .variable = 1, .coefficient = 5 },
        .{ .variable = 2, .coefficient = 5 },
        .{ .variable = 3, .coefficient = 9 },
        .{ .variable = 4, .coefficient = 12 },
    }, -ex.model.inf, 12);

    const x_lp = [_]f64{ 0.8, 0.8, 0.8, 0.0, 0.0 };
    var cstats = ec.Stats{};
    var proof = try ec.deriveRow(a, &m, 0, .upper, &x_lp, .{ .lift = true }, &cstats);
    defer proof.deinit();
    try require(try proof.verify(&m));
    try require(proof.cover_vars.len == 3 and proof.exact_rhs == 2);
    try require(proof.source_coeffs[3] == 2 and proof.source_coeffs[4] == 2);

    var sol_cov = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_cover = true, .exact_dual_bound = true });
    defer sol_cov.deinit();
    try require(sol_cov.status == .optimal and sol_cov.objective == -8 and sol_cov.nodes == 1);
    try require(ex.milp.feasible(&m, sol_cov.x, 0, true));

    // 2. Exact-rational 0-1 binary probing (`probe_binary = true` / `exact_probe = true`):
    //    b = 1 implies 2*y in [1, 1] (no integer solution), so probing fixes b = 0!
    var pm = ex.Model.init(a);
    defer pm.deinit();
    const b = try pm.addBinary(-5);
    _ = try pm.addInteger(0, 3, 1);
    _ = try pm.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = -4 } }, -3, ex.model.inf);
    _ = try pm.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = 6 } }, -ex.model.inf, 7);

    var pstats = rp.Stats{};
    var pres = try rp.presolve(a, &pm, .{ .probe_binary = true }, &pstats);
    defer pres.deinit();
    try require(pres.status == .tightened and try pres.verify(&pm));
    try require(pres.tightened.variables.items[b].lower == 0 and pres.tightened.variables.items[b].upper == 0);
    try require(pstats.probe_fixings == 1);

    std.debug.print(
        "PUBLIC exact-cover PASS (extremum {s}): cover_size={d}, lifted_vars={d}, milp_obj={d} (nodes={d}), probe_fixings={d}\n",
        .{ ex.version, proof.cover_vars.len, cstats.lifted_variables, sol_cov.objective, sol_cov.nodes, pstats.probe_fixings },
    );
}
