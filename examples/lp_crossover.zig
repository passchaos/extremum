//! Ordinary public consumer of Extremum v0.2.2 certified LP barrier-to-simplex crossover
//! and supernodal sparse AMD/LDL^T factorization.
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Multiple-optima LP: interior-point barrier converges to the analytic center (1, 1),
    // while certified crossover pushes the superbasic coordinate to an exact basic vertex
    // verified by untouched `src/certificate.zig` AND full-rank `BasisCertificate`!
    var face_lp = ex.Model.init(g);
    defer face_lp.deinit();
    _ = try face_lp.addVar(0.0, 2.0, -1.0);
    _ = try face_lp.addVar(0.0, 2.0, -1.0);
    _ = try face_lp.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    var bar_face = try ex.barrier.solve(&face_lp, .{ .tolerance = 1e-8 });
    defer bar_face.deinit();
    if (bar_face.status != .optimal or !(try bar_face.verify(&face_lp, &.{}, 1e-8))) return error.UnverifiedBarrier;

    var face_stats = ex.crossover.Stats{};
    var face_sol = try ex.crossover.crossoverFromBarrier(g, &face_lp, &bar_face, .{ .tolerance = 1e-8 }, &face_stats);
    defer face_sol.deinit();
    if (face_sol.status != .optimal or !(try face_sol.verify(&face_lp, 1e-6))) return error.UnverifiedCrossover;

    // 2. Sparse LP (n = 256) solved end-to-end with `barrier.solveLpWithCrossover`.
    const n: usize = 256;
    var sparse_lp = ex.Model.init(g);
    defer sparse_lp.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try sparse_lp.addVar(0.0, 2.0, c_j);
    }
    for (0..n / 2) |i| {
        const base = 2 * i;
        if (base + 3 < n) {
            _ = try sparse_lp.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 2.0 },
                .{ .variable = base + 2, .coefficient = 1.0 },
                .{ .variable = base + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and base + 1 < n) {
            _ = try sparse_lp.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    var b_stats = ex.barrier.Stats{};
    var c_stats = ex.crossover.Stats{};
    var sparse_sol = try ex.barrier.solveLpWithCrossover(
        g,
        &sparse_lp,
        .{ .tolerance = 1e-7, .kkt_solver = .sparse_ldl, .hsd = .off },
        .{ .tolerance = 1e-7 },
        &b_stats,
        &c_stats,
    );
    defer sparse_sol.deinit();
    if (sparse_sol.status != .optimal or !(try sparse_sol.verify(&sparse_lp, 1e-5))) return error.UnverifiedSparseCrossover;

    try out.print(
        "PUBLIC lp_crossover PASS (extremum {s}): FaceLP interior=({d:.3},{d:.3})->vertex=({d:.3},{d:.3}) sb={d} push={d}; SparseLP256 obj={d:.6} rank={d} res={e} cold={}\n",
        .{
            ex.version,
            bar_face.x[0],
            bar_face.x[1],
            face_sol.lp.x[0],
            face_sol.lp.x[1],
            face_stats.initial_superbasic,
            face_stats.primal_pushes,
            sparse_sol.objective,
            sparse_sol.basis_certificate.?.basis.len,
            sparse_sol.basis_certificate.?.max_basis_residual,
            c_stats.used_cold_fallback,
        },
    );
    try out.flush();
}
