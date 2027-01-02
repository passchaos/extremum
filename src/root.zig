//! Pure Zig 0.16 mathematical programming module, zero external dependencies.
pub const version = "0.2.6";
pub const sparse = @import("sparse.zig");
pub const sparse_ldl = @import("sparse_ldl.zig");
pub const certificate = @import("certificate.zig");
/// Checked exact row identities; source-bound cut proofs live in exact_gmi,
/// source dual/Farkas certificates live in rational_dual, checked exact FBBT
/// + 0-1 probing lives in rational_presolve, certified exact-rational LP/MILP
/// structural presolve & primal/dual/Farkas/ray postsolve live in exact_presolve,
/// checked exact 0-1 coefficient tightening lives in exact_coeff_tighten,
/// zero-tolerance certified primal heuristics live in exact_heuristic,
/// zero-tolerance certified RINS/DINS/local-branching/guided-diving LNS live
/// in exact_lns, checked exact 0-1 conflict graph + clique cuts live in
/// exact_conflict, checked exact variable/implied bounds live in
/// exact_implied_bounds, checked exact 0-1 knapsack cover cuts + lifting live
/// in exact_cover, checked exact reduced-cost variable fixing lives in
/// exact_rc_fix, checked exact 1-row MIR/c-MIR cuts live in exact_mir,
/// checked exact 2-row aggregated MIR/c-MIR cuts live in exact_aggr_cuts,
/// checked exact `{0, 1/2}` Chvatal-Gomory cuts via GF(2) elimination live in exact_zero_half,
/// certified Mehrotra/Nesterov-Todd LP/QP/SOCP/RSOCP interior-point barrier
/// solver lives in barrier, barrier-to-simplex crossover lives in crossover,
/// and certified hyper-sparse Dual Simplex (Gilbert-Peierls DFS FTRAN/BTRAN,
/// Markowitz degree-bucket LU, Forrest-Tomlin updates, BFRT, DSE) lives in
/// dual_simplex.
pub const rational_basis = @import("rational_basis.zig");
pub const simplex = @import("simplex.zig");
pub const model = @import("model.zig");
pub const presolve = @import("presolve.zig");
pub const rational_presolve = @import("rational_presolve.zig");
pub const exact_presolve = @import("exact_presolve.zig");
pub const exact_coeff_tighten = @import("exact_coeff_tighten.zig");
pub const exact_conflict = @import("exact_conflict.zig");
pub const exact_implied_bounds = @import("exact_implied_bounds.zig");
pub const exact_heuristic = @import("exact_heuristic.zig");
pub const exact_lns = @import("exact_lns.zig");
pub const exact_cover = @import("exact_cover.zig");
pub const exact_mir = @import("exact_mir.zig");
pub const exact_aggr_cuts = @import("exact_aggr_cuts.zig");
pub const exact_zero_half = @import("exact_zero_half.zig");
pub const exact_rc_fix = @import("exact_rc_fix.zig");
pub const exact_gmi = @import("exact_gmi.zig");
pub const rational_dual = @import("rational_dual.zig");
pub const milp = @import("milp.zig");
pub const curvature = @import("curvature.zig");
pub const qp = @import("qp.zig");
pub const barrier = @import("barrier.zig");
pub const crossover = @import("crossover.zig");
pub const dual_simplex = @import("dual_simplex.zig");
pub const mps = @import("mps.zig");
pub const Model = model.Model;
test {
    _ = @import("tests.zig");
    _ = @import("rational_basis_test.zig");
    _ = @import("exact_gmi_test.zig");
    _ = @import("rational_dual_test.zig");
    _ = @import("rational_presolve_test.zig");
    _ = @import("exact_coeff_tighten_test.zig");
    _ = @import("exact_conflict_test.zig");
    _ = @import("exact_implied_bounds_test.zig");
    _ = @import("exact_heuristic_test.zig");
    _ = @import("exact_lns_test.zig");
    _ = @import("exact_cover_test.zig");
    _ = @import("exact_rc_fix_test.zig");
    _ = @import("exact_mir_test.zig");
    _ = @import("exact_aggr_cuts_test.zig");
    _ = @import("exact_zero_half_test.zig");
    _ = @import("clock_guard_test.zig");
    _ = @import("sparse_ldl_test.zig");
    _ = @import("barrier_test.zig");
    _ = @import("crossover_test.zig");
    _ = @import("dual_simplex_test.zig");
    _ = @import("exact_presolve_test.zig");
}
