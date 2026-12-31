//! Ordinary public consumer: imports only the `extremum` module.
const std = @import("std");
const ex = @import("extremum");
const ct = ex.exact_coeff_tighten;
const eh = ex.exact_heuristic;

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;

    // 1. Checked exact-rational 0-1 coefficient tightening (`extremum.exact_coeff_tighten`):
    //    Loose big-M variable upper bound: min -2*s + 8*y  s.t.  s - 10*y <= 0,  s in [0, 7], y in {0, 1}.
    //    U_row = 7 > 0, U_row < rhs - (-10) = 10 -> tightens -10*y to -7*y (closing root LP gap from -8.4 to -6.0!).
    var m_ct = ex.Model.init(a);
    defer m_ct.deinit();
    _ = try m_ct.addVar(0, 7, -2); // 0: s continuous
    _ = try m_ct.addBinary(8); // 1: y binary
    _ = try m_ct.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } }, -ex.model.inf, 0);

    var ct_stats = ct.Stats{};
    var ct_proof = try ct.deriveRow(a, &m_ct, 0, .upper, .{}, &ct_stats);
    defer ct_proof.deinit();
    try require(try ct_proof.verify(&m_ct));
    try require(ct_proof.terms[1].coefficient == -7.0 and ct_proof.rhs == 0.0);

    var sol_ct = try m_ct.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_coeff_tighten = true });
    defer sol_ct.deinit();
    try require(sol_ct.status == .optimal and @abs(sol_ct.objective - (-6.0)) <= 1e-12 and sol_ct.nodes == 1);
    try require(ex.milp.feasible(&m_ct, sol_ct.x, 0, true));

    // 2. Zero-tolerance exact-rational certified primal heuristics (`extremum.exact_heuristic`):
    //    4-period lot-sizing model where naive root LP rounding is infeasible,
    //    while lock-guided exact rounding + residual continuous LP + 1-flip/RINS polish
    //    immediately certifies a zero-tolerance PrimalProof at depth 0!
    var m_ls = ex.Model.init(a);
    defer m_ls.deinit();
    const T = 4;
    const demand = [T]f64{ 14, 18, 12, 20 };
    const cap = [T]f64{ 40, 40, 40, 40 };
    const setup = [T]f64{ 60, 55, 65, 50 };
    for (0..T) |t| _ = try m_ls.addBinary(setup[t]);
    for (0..T) |t| _ = try m_ls.addVar(0, cap[t], 2);
    for (0..T) |_| _ = try m_ls.addVar(0, 64, 2);
    for (0..T) |t| {
        _ = try m_ls.addConstraint(&.{ .{ .variable = T + t, .coefficient = 1 }, .{ .variable = t, .coefficient = -cap[t] } }, -ex.model.inf, 0);
        if (t == 0) {
            _ = try m_ls.addConstraint(&.{ .{ .variable = T + t, .coefficient = 1 }, .{ .variable = 2 * T + t, .coefficient = -1 } }, demand[t], demand[t]);
        } else {
            _ = try m_ls.addConstraint(&.{
                .{ .variable = 2 * T + t - 1, .coefficient = 1 },
                .{ .variable = T + t, .coefficient = 1 },
                .{ .variable = 2 * T + t, .coefficient = -1 },
            }, demand[t], demand[t]);
        }
    }

    var lp = try m_ls.solveLp(.{});
    defer lp.deinit();
    var hstats = eh.Stats{};
    const maybe_primal = try eh.searchModel(a, &m_ls, &lp, null, .{}, &hstats);
    try require(maybe_primal != null);
    var pproof = maybe_primal.?;
    defer pproof.deinit();
    try require(try pproof.verify(&m_ls));
    try require(ex.milp.feasible(&m_ls, pproof.x, 0, true));

    // Confirm 1-ULP row violation is rejected by `certify` (zero tolerance!).
    var m_ulp = ex.Model.init(a);
    defer m_ulp.deinit();
    _ = try m_ulp.addVar(0, 10, 1);
    _ = try m_ulp.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, 1, ex.model.inf);
    const bad = eh.certify(a, &m_ulp, &.{1.0 / 3.0}, .{}, null);
    try require(std.meta.isError(bad));

    std.debug.print(
        "PUBLIC exact-coeff-tighten/primal PASS (extremum {s}): tightened_coeff={d:.0} (nodes={d}), root_primal_obj={d:.2} ({s})\n",
        .{ ex.version, ct_proof.terms[1].coefficient, sol_ct.nodes, pproof.objective, @tagName(pproof.strategy) },
    );
}
