const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const mod = b.addModule("extremum", .{ .root_source_file = b.path("src/root.zig"), .target = target, .optimize = optimize });
    const exe = b.addExecutable(.{ .name = "extremum", .root_module = b.createModule(.{ .root_source_file = b.path("src/cli.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "extremum", .module = mod }} }) });
    b.installArtifact(exe);
    const tests = b.addTest(.{ .root_module = mod });
    const test_step = b.step("test", "Run unit, oracle, and allocation-failure tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    const bench = b.addExecutable(.{ .name = "extremum-bench", .root_module = b.createModule(.{ .root_source_file = b.path("bench/main.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "extremum", .module = mod }} }) });
    const run = b.addRunArtifact(bench);
    if (b.args) |args| run.addArgs(args);
    b.step("bench", "Measure deterministic solver benchmarks").dependOn(&run.step);
    const basis_mod = b.createModule(.{ .root_source_file = b.path("src/rational_basis.zig"), .target = target, .optimize = optimize });
    const basis_bench = b.addExecutable(.{ .name = "extremum-rational-basis-bench", .root_module = b.createModule(.{ .root_source_file = b.path("bench/rational_basis.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "rational_basis", .module = basis_mod }} }) });
    b.step("bench-rational-basis", "Measure standalone exact row recovery payload and time").dependOn(&b.addRunArtifact(basis_bench).step);
    const exact_bench = b.addExecutable(.{ .name = "extremum-exact-gmi-bench", .root_module = b.createModule(.{ .root_source_file = b.path("bench/exact_gmi.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "extremum", .module = mod }} }) });
    const run_exact_bench = b.addRunArtifact(exact_bench);
    if (b.args) |args| run_exact_bench.addArgs(args);
    b.step("bench-exact-gmi", "Compare opt-in exact GMI with the corrective cut path").dependOn(&run_exact_bench.step);
    const exact_example = b.addExecutable(.{ .name = "extremum-exact-gmi-example", .root_module = b.createModule(.{ .root_source_file = b.path("examples/exact_gmi.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "extremum", .module = mod }} }) });
    b.step("example-exact-gmi", "Run an ordinary public exact GMI consumer").dependOn(&b.addRunArtifact(exact_example).step);
    const basis_example = b.addExecutable(.{ .name = "extremum-rational-basis-example", .root_module = b.createModule(.{ .root_source_file = b.path("examples/rational_basis.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "extremum", .module = mod }} }) });
    b.step("example-rational-basis", "Run an ordinary public extremum.rational_basis consumer").dependOn(&b.addRunArtifact(basis_example).step);
}
