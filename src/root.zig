//! Pure Zig 0.16 mathematical programming module, zero external dependencies.
pub const version = "0.1.6";
pub const sparse = @import("sparse.zig");
pub const certificate = @import("certificate.zig");
/// Checked exact row identities; source-bound cut proofs live in exact_gmi,
/// source dual/Farkas certificates live in rational_dual, checked exact FBBT
/// + 0-1 probing lives in rational_presolve, and checked exact 0-1 knapsack
/// cover cuts + lifting live in exact_cover.
pub const rational_basis = @import("rational_basis.zig");
pub const simplex = @import("simplex.zig");
pub const model = @import("model.zig");
pub const presolve = @import("presolve.zig");
pub const rational_presolve = @import("rational_presolve.zig");
pub const exact_cover = @import("exact_cover.zig");
pub const exact_gmi = @import("exact_gmi.zig");
pub const rational_dual = @import("rational_dual.zig");
pub const milp = @import("milp.zig");
pub const curvature = @import("curvature.zig");
pub const qp = @import("qp.zig");
pub const mps = @import("mps.zig");
pub const Model = model.Model;
test {
    _ = @import("tests.zig");
    _ = @import("rational_basis_test.zig");
    _ = @import("exact_gmi_test.zig");
    _ = @import("rational_dual_test.zig");
    _ = @import("rational_presolve_test.zig");
    _ = @import("exact_cover_test.zig");
}
