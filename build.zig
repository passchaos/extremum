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
}
