//! Ordinary public consumer: imports only the `extremum` module.
const std = @import("std");
const ex = @import("extremum");
const em = ex.exact_mir;
const rcf = ex.exact_rc_fix;
const rd = ex.rational_dual;

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;

    // 1. Checked exact-rational 1-row c-MIR cut (`extremum.exact_mir`):
    //    Mixed continuous + binary lot-sizing demand row:
    //      min s + 8*x  s.t.  s + 10*x >= 7,  s in [0, 20],  x in {0, 1}.
    //    Complementing x = 1 - y_x and scaling by divisor delta = 10 derives the exact
    //    c-MIR facet `-s - 7*x <= -7` (`s + 7*x >= 7`), closing the root MILP gap in 1 node!
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 20, 1); // 0: s continuous
    _ = try m.addBinary(8); // 1: x binary
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 7, ex.model.inf);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var mstats = em.Stats{};
    var mir_proof = try em.deriveRow(a, &m, 0, .lower, lp.x, .{}, &mstats);
    defer mir_proof.deinit();
    try require(try mir_proof.verify(&m));
    try require(mir_proof.int_coeffs[0] == -1 and mir_proof.int_coeffs[1] == -7 and mir_proof.int_rhs == -7);

    var sol_mir = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_mir = true, .exact_dual_bound = true });
    defer sol_mir.deinit();
    try require(sol_mir.status == .optimal and @abs(sol_mir.objective - 7.0) <= 1e-12 and sol_mir.nodes == 1);
    try require(ex.milp.feasible(&m, sol_mir.x, 0, true));

    // 2. Checked exact-rational reduced-cost variable fixing (`extremum.exact_rc_fix`):
    //    min 2*x0 + 5*x1 - 4*x2 + 3*y + z  s.t.  z >= 1
    //    With certified LP dual bound z_D = -3 and feasible incumbent x_inc = (1, 0, 1, 0, 1) (z_U = -1):
    //    - x0 (rc = +2): -3 + 2*1 == -1 == z_U (equal-optimum tie -> preserved [0, 1]!)
    //    - x1 (rc = +5): -3 + 5*1 = +2 > -1 -> fixed x1 = 0!
    //    - x2 (rc = -4): -3 + 4*1 = +1 > -1 -> fixed x2 = 1!
    //    - y  (rc = +3, integer in [0, +inf)): -3 + 3*1 = 0 > -1 -> tightened to [0, 0]!
    var rm = ex.Model.init(a);
    defer rm.deinit();
    _ = try rm.addBinary(2); // 0: x0 (exact tie)
    _ = try rm.addBinary(5); // 1: x1 (fixed to 0)
    _ = try rm.addBinary(-4); // 2: x2 (fixed to 1)
    _ = try rm.addInteger(0, ex.model.inf, 3); // 3: y (fixed to 0 from +inf)
    _ = try rm.addVar(0, 10, 1); // 4: z continuous
    _ = try rm.addConstraint(&.{.{ .variable = 4, .coefficient = 1 }}, 1, ex.model.inf);

    var rlp = try rm.solveLp(.{});
    defer rlp.deinit();
    const x_inc = [_]f64{ 1, 0, 1, 0, 1 };
    var rstats = rcf.Stats{};
    var dstats = rd.Stats{};
    var rc_proof = try rcf.deriveFromLp(a, &rm, &rlp, &x_inc, .{}, &rstats, &dstats);
    defer rc_proof.deinit();
    try require(try rc_proof.verify(&rm));
    try require(rc_proof.status == .tightened and rc_proof.fixed_variables == 3);
    try require(rc_proof.tightened_upper[0] == 1); // tie preserved!
    try require(rc_proof.tightened_upper[1] == 0 and rc_proof.tightened_lower[2] == 1 and rc_proof.tightened_upper[3] == 0);

    std.debug.print(
        "PUBLIC exact-mir/rc-fix PASS (extremum {s}): mir_rhs={d} (nodes={d}), rc_fixed={d} (tie_x0_hi={d:.0})\n",
        .{ ex.version, mir_proof.int_rhs, sol_mir.nodes, rc_proof.fixed_variables, rc_proof.tightened_upper[0] },
    );
}
