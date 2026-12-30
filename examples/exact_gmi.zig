//! Ordinary consumer: imports only the public package module.
const std = @import("std");
const ex = @import("extremum");

fn require(ok: bool) !void {
    if (!ok) return error.PublicContractMismatch;
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    var m = ex.Model.init(a);
    defer m.deinit();
    const x = try m.addInteger(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = x, .coefficient = 9 }}, -ex.model.inf, 7);

    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var context = try ex.exact_gmi.context(a, &m, &lp);
    defer context.deinit();
    var statistics = ex.exact_gmi.Stats{};
    var proof = try ex.exact_gmi.compile(&context, x, .{}, &statistics);
    defer proof.deinit();
    try require(try proof.verify(&context, &m));
    try require(proof.terms.len == 1 and proof.terms[0].variable == x);
    try require(proof.terms[0].coefficient == -1 and proof.lower == 0);
    try require(try proof.row.lambda[0].eql(try ex.rational_basis.Rational.init(1, 9)));
    try require(try proof.row.projection.rhs.eql(try ex.rational_basis.Rational.init(7, 9)));

    var altered = try m.clone(a);
    defer altered.deinit();
    altered.constraints.items[0].upper = 9;
    try require(!try proof.verify(&context, &altered));

    var disabled = try m.solveMilp(.{});
    defer disabled.deinit();
    var enabled = try m.solveMilp(.{ .exact_gmi = true });
    defer enabled.deinit();
    try require(disabled.status == .optimal and enabled.status == .optimal);
    try require(disabled.objective == 0 and enabled.objective == 0);
    try require(disabled.exact_gmi_stats.admitted == 0 and enabled.exact_gmi_stats.admitted == 1);
    try require(ex.milp.feasible(&m, enabled.x, 0, true));

    // Public separate owns a different row allocation; proof/context stay valid
    // only against their pre-admission source, not a stale current source.
    var destination = try m.clone(a);
    defer destination.deinit();
    var admitted_stats = ex.exact_gmi.Stats{};
    const admitted = try ex.exact_gmi.separate(&destination, &lp, 8, .{}, &admitted_stats);
    try require(admitted == 1 and destination.constraints.items.len == 2);
    try require(destination.constraints.items[1].terms.ptr != proof.terms.ptr);
    try require(!try proof.verify(&context, &destination));
    try require(try proof.verify(&context, &m));
    const stale = try ex.exact_gmi.separate(&destination, &lp, 8, .{}, &admitted_stats);
    try require(stale == 0 and destination.constraints.items.len == 2);
    std.debug.print("PUBLIC exact-GMI PASS: 1/9 row, -x>=0 stored exactly, stale source rejected, default-off=0 enabled=1 cuts; objective=0\n", .{});
}
