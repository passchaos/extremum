const std = @import("std");
const ex = @import("root.zig");
const sldl = ex.sparse_ldl;
const sparse = ex.sparse;
const g = std.testing.allocator;

fn maxResidual(a: sparse.CscMatrix, x: []const f64, b: []const f64) !f64 {
    const ax = try g.alloc(f64, a.rows);
    defer g.free(ax);
    try a.spmv(x, ax);
    var err: f64 = 0.0;
    for (ax, b) |avi, bi| err = @max(err, @abs(avi - bi));
    return err;
}

test "sparse_ldl solves empty, 1x1, and SPD tridiagonal systems" {
    // Empty 0x0
    {
        var a = try sparse.CscMatrix.init(g, 0, 0, &.{});
        defer a.deinit();
        var f = try sldl.SparseLdlt.factor(g, a, .amd, .{});
        defer f.deinit();
        try f.solveRefined(&.{}, &.{}, 2);
    }
    // 1x1
    {
        var a = try sparse.CscMatrix.init(g, 1, 1, &.{.{ .row = 0, .col = 0, .value = 4.0 }});
        defer a.deinit();
        var f = try sldl.SparseLdlt.factor(g, a, .amd, .{});
        defer f.deinit();
        var x = [_]f64{0};
        try f.solveRefined(&.{10.0}, &x, 2);
        try std.testing.expect(@abs(x[0] - 2.5) < 1e-14);
    }
    // Tridiagonal SPD (n = 64)
    {
        const n: usize = 64;
        var entries: std.ArrayList(sparse.Entry) = .empty;
        defer entries.deinit(g);
        for (0..n) |i| {
            try entries.append(g, .{ .row = i, .col = i, .value = 4.0 });
            if (i + 1 < n) {
                try entries.append(g, .{ .row = i, .col = i + 1, .value = -1.0 });
                try entries.append(g, .{ .row = i + 1, .col = i, .value = -1.0 });
            }
        }
        var a = try sparse.CscMatrix.init(g, n, n, entries.items);
        defer a.deinit();

        const b = try g.alloc(f64, n);
        defer g.free(b);
        const x = try g.alloc(f64, n);
        defer g.free(x);
        for (0..n) |i| b[i] = @as(f64, @floatFromInt((i * 7 + 3) % 13)) - 6.0;

        for ([_]sldl.Ordering{ .natural, .amd }) |ord| {
            var f = try sldl.SparseLdlt.factor(g, a, ord, .{});
            defer f.deinit();
            try f.solveRefined(b, x, 2);
            try std.testing.expect((try maxResidual(a, x, b)) < 1e-13);
        }
    }
}

test "sparse_ldl AMD reduces fill dramatically on arrowhead and 2D grid matrices" {
    // 1. Arrowhead matrix (n = 80): vertex 0 connected to all 1..79.
    // Natural ordering produces full dense L (nnz_l = 79*78/2 + 79 = 3160).
    // AMD orders 1..79 first and vertex 0 last -> ZERO fill (nnz_l = 79)!
    {
        const n: usize = 80;
        var entries: std.ArrayList(sparse.Entry) = .empty;
        defer entries.deinit(g);
        try entries.append(g, .{ .row = 0, .col = 0, .value = 100.0 });
        for (1..n) |i| {
            try entries.append(g, .{ .row = i, .col = i, .value = 5.0 });
            try entries.append(g, .{ .row = 0, .col = i, .value = 0.5 });
            try entries.append(g, .{ .row = i, .col = 0, .value = 0.5 });
        }
        var a = try sparse.CscMatrix.init(g, n, n, entries.items);
        defer a.deinit();

        var sym_nat = try sldl.Symbolic.analyzeCsc(g, a, .natural);
        defer sym_nat.deinit();
        var sym_amd = try sldl.Symbolic.analyzeCsc(g, a, .amd);
        defer sym_amd.deinit();

        try std.testing.expectEqual(@as(usize, 3160), sym_nat.nnz_l);
        try std.testing.expectEqual(@as(usize, 79), sym_amd.nnz_l);

        var num = try sldl.Numeric.init(g, &sym_amd);
        defer num.deinit();
        try num.loadValues(&sym_amd, a.value);
        _ = try num.factor(&sym_amd, .{});

        const b = try g.alloc(f64, n);
        defer g.free(b);
        const x = try g.alloc(f64, n);
        defer g.free(x);
        for (0..n) |i| b[i] = @as(f64, @floatFromInt(i + 1));
        try num.solveRefined(&sym_amd, b, x, 2);
        try std.testing.expect((try maxResidual(a, x, b)) < 1e-12);
    }

    // 2. 12x12 2D grid Laplacian (n = 144): AMD significantly beats natural ordering.
    {
        const side: usize = 12;
        const n = side * side;
        var entries: std.ArrayList(sparse.Entry) = .empty;
        defer entries.deinit(g);
        for (0..side) |r| {
            for (0..side) |c| {
                const u = r * side + c;
                try entries.append(g, .{ .row = u, .col = u, .value = 5.0 });
                if (r + 1 < side) {
                    const v = (r + 1) * side + c;
                    try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                    try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
                }
                if (c + 1 < side) {
                    const v = r * side + (c + 1);
                    try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                    try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
                }
            }
        }
        var a = try sparse.CscMatrix.init(g, n, n, entries.items);
        defer a.deinit();

        var sym_nat = try sldl.Symbolic.analyzeCsc(g, a, .natural);
        defer sym_nat.deinit();
        var sym_amd = try sldl.Symbolic.analyzeCsc(g, a, .amd);
        defer sym_amd.deinit();

        try std.testing.expect(sym_amd.nnz_l < sym_nat.nnz_l);

        var num = try sldl.Numeric.init(g, &sym_amd);
        defer num.deinit();
        try num.loadValues(&sym_amd, a.value);
        _ = try num.factor(&sym_amd, .{});
        const b = try g.alloc(f64, n);
        defer g.free(b);
        const x = try g.alloc(f64, n);
        defer g.free(x);
        for (0..n) |i| b[i] = @sin(@as(f64, @floatFromInt(i + 1)));
        try num.solveRefined(&sym_amd, b, x, 2);
        try std.testing.expect((try maxResidual(a, x, b)) < 1e-12);
    }
}

test "sparse_ldl solves indefinite SQD KKT systems with symbolic reuse and dynamic regularization" {
    // Indefinite SQD KKT matrix: [ H, A^T; A, -reg*I ] with n_p = 20, n_d = 10.
    const np: usize = 20;
    const nd: usize = 10;
    const dim = np + nd;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);

    for (0..np) |j| {
        try entries.append(g, .{ .row = j, .col = j, .value = 2.0 + @as(f64, @floatFromInt(j % 5)) });
        if (j + 1 < np) {
            try entries.append(g, .{ .row = j, .col = j + 1, .value = -0.3 });
            try entries.append(g, .{ .row = j + 1, .col = j, .value = -0.3 });
        }
    }
    for (0..nd) |r| {
        const row_idx = np + r;
        const c0 = 2 * r;
        const c1 = 2 * r + 1;
        try entries.append(g, .{ .row = row_idx, .col = c0, .value = 1.0 });
        try entries.append(g, .{ .row = c0, .col = row_idx, .value = 1.0 });
        try entries.append(g, .{ .row = row_idx, .col = c1, .value = -1.5 });
        try entries.append(g, .{ .row = c1, .col = row_idx, .value = -1.5 });
        try entries.append(g, .{ .row = row_idx, .col = row_idx, .value = -1e-9 });
    }

    var a = try sparse.CscMatrix.init(g, dim, dim, entries.items);
    defer a.deinit();

    var sign_pattern: [dim]i8 = undefined;
    for (0..np) |i| sign_pattern[i] = 1;
    for (np..dim) |i| sign_pattern[i] = -1;

    var sym = try sldl.Symbolic.analyzeCsc(g, a, .amd);
    defer sym.deinit();
    var num = try sldl.Numeric.init(g, &sym);
    defer num.deinit();

    var b: [dim]f64 = undefined;
    var x: [dim]f64 = undefined;
    for (0..dim) |i| b[i] = @as(f64, @floatFromInt((i * 11 + 5) % 19)) - 9.0;

    // Repeated numeric refactorizations reusing the SAME Symbolic analysis.
    for (0..10) |iter| {
        // Scale primal diagonal entries on each iteration.
        const scale = 1.0 + 0.5 * @as(f64, @floatFromInt(iter));
        for (0..np) |j| {
            const slot = sym.findSlot(j, j).?;
            if (iter == 0) {
                try num.loadValues(&sym, a.value);
                break;
            }
            num.ap_val[slot] = (2.0 + @as(f64, @floatFromInt(j % 5))) * scale;
        }
        if (iter > 0) {
            for (0..np) |j| {
                const slot = sym.findSlot(j, j).?;
                num.ap_val[slot] = (2.0 + @as(f64, @floatFromInt(j % 5))) * scale;
                // Update `a` diagonal too so residual check matches.
                for (a.ptr[j]..a.ptr[j + 1]) |k| {
                    if (a.index[k] == j) a.value[k] = num.ap_val[slot];
                }
            }
        }
        _ = try num.factor(&sym, .{
            .dynamic_reg_eps = 1e-13,
            .dynamic_reg_delta = 1e-7,
            .sign_pattern = &sign_pattern,
        });
        try num.solveRefined(&sym, &b, &x, 3);
        try std.testing.expect((try maxResidual(a, &x, &b)) < 1e-11);
    }

    // Strict singular rejection vs dynamic regularization recovery on rank-deficient matrix.
    var sing = try sparse.CscMatrix.init(g, 2, 2, &.{
        .{ .row = 0, .col = 0, .value = 1.0 },
        .{ .row = 0, .col = 1, .value = 1.0 },
        .{ .row = 1, .col = 0, .value = 1.0 },
        .{ .row = 1, .col = 1, .value = 1.0 },
    });
    defer sing.deinit();
    try std.testing.expectError(error.Singular, sldl.SparseLdlt.factor(g, sing, .amd, .{
        .dynamic_reg_eps = 1e-12,
        .dynamic_reg_delta = 0.0,
    }));
    var recovered = try sldl.SparseLdlt.factor(g, sing, .amd, .{
        .dynamic_reg_eps = 1e-12,
        .dynamic_reg_delta = 1e-6,
    });
    defer recovered.deinit();
    try std.testing.expectEqual(@as(usize, 1), recovered.info.dynamic_reg_count);
}

test "sparse_ldl rejects non-symmetric and malformed matrices" {
    var nonsym = try sparse.CscMatrix.init(g, 2, 2, &.{
        .{ .row = 0, .col = 0, .value = 2.0 },
        .{ .row = 0, .col = 1, .value = 1.0 },
        .{ .row = 1, .col = 0, .value = -1.0 },
        .{ .row = 1, .col = 1, .value = 2.0 },
    });
    defer nonsym.deinit();
    try std.testing.expectError(error.NotSymmetric, sldl.Symbolic.analyzeCsc(g, nonsym, .amd));

    var rect = try sparse.CscMatrix.init(g, 2, 3, &.{});
    defer rect.deinit();
    try std.testing.expectError(error.InvalidMatrix, sldl.Symbolic.analyzeCsc(g, rect, .amd));
}

fn oomSparseLdlGrid(a: std.mem.Allocator) !void {
    // Exercises quotient-graph AMD (including element absorption), symbolic etree/L,
    // numeric factorization, solve, and iterative refinement under exhaustive OOM injection.
    const side: usize = 5;
    const n = side * side;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(a);
    for (0..side) |r| {
        for (0..side) |c| {
            const u = r * side + c;
            try entries.append(a, .{ .row = u, .col = u, .value = 5.0 });
            if (r + 1 < side) {
                const v = (r + 1) * side + c;
                try entries.append(a, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(a, .{ .row = v, .col = u, .value = -1.0 });
            }
            if (c + 1 < side) {
                const v = r * side + (c + 1);
                try entries.append(a, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(a, .{ .row = v, .col = u, .value = -1.0 });
            }
        }
    }
    var mat = try sparse.CscMatrix.init(a, n, n, entries.items);
    defer mat.deinit();

    var f = try sldl.SparseLdlt.factor(a, mat, .amd, .{ .static_reg_eps = 1e-12 });
    defer f.deinit();

    var b: [n]f64 = undefined;
    var x: [n]f64 = undefined;
    for (0..n) |i| b[i] = @as(f64, @floatFromInt(i + 1));
    try f.solveRefined(&b, &x, 2);
}

fn oomSparseLdlArrowhead(a: std.mem.Allocator) !void {
    // n = 68 (> 64) with dense hub vertex 0 (degree 67 >= max(32, 10*sqrt(68)=80)? Wait:
    // use n = 100 so 10*sqrt(100) = 100, or hub degree 99 -> let's use n = 121 (10*11=110) with
    // hub degree 120 so the dense-vertex deferral branch in AMD is also exhaustively OOM-tested!).
    const n: usize = 121;
    var upper_ptr = try a.alloc(usize, n + 1);
    defer a.free(upper_ptr);
    var upper_idx: std.ArrayList(usize) = .empty;
    defer upper_idx.deinit(a);
    upper_ptr[0] = 0;
    try upper_idx.append(a, 0);
    upper_ptr[1] = 1;
    for (1..n) |j| {
        try upper_idx.append(a, 0);
        try upper_idx.append(a, j);
        upper_ptr[j + 1] = upper_idx.items.len;
    }
    var sym = try sldl.Symbolic.analyzeUpper(a, n, upper_ptr, upper_idx.items, .amd);
    defer sym.deinit();
    var num = try sldl.Numeric.init(a, &sym);
    defer num.deinit();
    const vals = try a.alloc(f64, upper_idx.items.len);
    defer a.free(vals);
    vals[0] = 200.0;
    for (1..n) |j| {
        vals[2 * j - 1] = 0.25;
        vals[2 * j] = 4.0;
    }
    try num.loadValues(&sym, vals);
    _ = try num.factor(&sym, .{});
}

test "sparse_ldl exhaustive OOM safety on grid and dense-hub arrowhead" {
    try std.testing.checkAllAllocationFailures(g, oomSparseLdlGrid, .{});
    try std.testing.checkAllAllocationFailures(g, oomSparseLdlArrowhead, .{});
}

test "sparse_ldl guards subnormal pivot reciprocal overflow when dynamic_reg_eps == 0" {
    const subnormal = std.math.floatTrueMin(f64); // 5e-324

    // Subnormal pivots with dynamic_reg_eps == 0 and dynamic_reg_delta == 0 must return error.Singular.
    for ([_]f64{ subnormal, -subnormal, 1e-310 }) |piv| {
        var a = try sparse.CscMatrix.init(g, 1, 1, &.{
            .{ .row = 0, .col = 0, .value = piv },
        });
        defer a.deinit();
        try std.testing.expectError(error.Singular, sldl.SparseLdlt.factor(g, a, .amd, .{
            .static_reg_eps = 0.0,
            .dynamic_reg_eps = 0.0,
            .dynamic_reg_delta = 0.0,
        }));
    }

    // 2x2 diagonal with a subnormal second pivot must also return error.Singular.
    {
        var a = try sparse.CscMatrix.init(g, 2, 2, &.{
            .{ .row = 0, .col = 0, .value = 2.0 },
            .{ .row = 1, .col = 1, .value = subnormal },
        });
        defer a.deinit();
        try std.testing.expectError(error.Singular, sldl.SparseLdlt.factor(g, a, .amd, .{
            .static_reg_eps = 0.0,
            .dynamic_reg_eps = 0.0,
            .dynamic_reg_delta = 0.0,
        }));
    }

    // When dynamic_reg_delta > 0 (finite reciprocal), subnormal pivot triggers dynamic regularization.
    {
        var a = try sparse.CscMatrix.init(g, 1, 1, &.{
            .{ .row = 0, .col = 0, .value = subnormal },
        });
        defer a.deinit();
        var f = try sldl.SparseLdlt.factor(g, a, .amd, .{
            .static_reg_eps = 0.0,
            .dynamic_reg_eps = 0.0,
            .dynamic_reg_delta = 1e-6,
        });
        defer f.deinit();
        try std.testing.expectEqual(@as(usize, 1), f.info.dynamic_reg_count);
        var x = [_]f64{0.0};
        try f.solve(&.{1.0}, &x);
        try std.testing.expect(std.math.isFinite(x[0]));
        try std.testing.expect(@abs(x[0] - 1e6) < 1e-6);
        try f.solveRefined(&.{1.0}, &x, 2);
        try std.testing.expect(std.math.isFinite(x[0]));
    }

    // Even a subnormal dynamic_reg_delta must fail closed with error.Singular instead of writing +inf.
    {
        var a = try sparse.CscMatrix.init(g, 1, 1, &.{
            .{ .row = 0, .col = 0, .value = 0.0 },
        });
        defer a.deinit();
        try std.testing.expectError(error.Singular, sldl.SparseLdlt.factor(g, a, .amd, .{
            .static_reg_eps = 0.0,
            .dynamic_reg_eps = 0.0,
            .dynamic_reg_delta = subnormal,
        }));
    }
}

test "sparse_ldl postordering and fundamental supernode fusion match natural factorization" {
    // 10x10 2D grid + dense 6-vertex separator (creates large multi-column supernodes with width >= 4).
    const side: usize = 10;
    const n = side * side;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (0..side) |r| {
        for (0..side) |c| {
            const u = r * side + c;
            try entries.append(g, .{ .row = u, .col = u, .value = 8.0 + @as(f64, @floatFromInt(u % 5)) });
            if (r + 1 < side) {
                const v = (r + 1) * side + c;
                try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
            }
            if (c + 1 < side) {
                const v = r * side + (c + 1);
                try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
            }
            if (r + 1 < side and c + 1 < side) {
                const v = (r + 1) * side + (c + 1);
                try entries.append(g, .{ .row = u, .col = v, .value = -0.25 });
                try entries.append(g, .{ .row = v, .col = u, .value = -0.25 });
            }
        }
    }
    var a = try sparse.CscMatrix.init(g, n, n, entries.items);
    defer a.deinit();

    var f_amd = try sldl.SparseLdlt.factor(g, a, .amd, .{});
    defer f_amd.deinit();
    var f_nat = try sldl.SparseLdlt.factor(g, a, .natural, .{});
    defer f_nat.deinit();

    // Postordered AMD must merge nontrivial multi-column supernodes (width >= 4) and reduce fill.
    var max_sn_width: usize = 0;
    for (0..f_amd.symbolic.num_supernodes) |s| {
        max_sn_width = @max(max_sn_width, f_amd.symbolic.sn_ptr[s + 1] - f_amd.symbolic.sn_ptr[s]);
    }
    try std.testing.expect(max_sn_width >= 4);
    try std.testing.expect(f_amd.symbolic.num_supernodes < n);
    try std.testing.expect(f_amd.symbolic.nnz_l < f_nat.symbolic.nnz_l);

    // Verify CSR reach matches CSC L identically.
    try std.testing.expectEqual(f_amd.symbolic.nnz_l, f_amd.symbolic.l_row_ptr[n]);
    for (0..n) |k| {
        const rs = f_amd.symbolic.l_row_ptr[k];
        const re = f_amd.symbolic.l_row_ptr[k + 1];
        for (rs..re) |rp| {
            if (rp > rs) try std.testing.expect(f_amd.symbolic.l_row_col[rp] > f_amd.symbolic.l_row_col[rp - 1]);
            try std.testing.expect(f_amd.symbolic.l_row_col[rp] < k);
        }
    }

    const b = try g.alloc(f64, n);
    defer g.free(b);
    const x_amd = try g.alloc(f64, n);
    defer g.free(x_amd);
    const x_nat = try g.alloc(f64, n);
    defer g.free(x_nat);
    for (0..n) |i| b[i] = @cos(@as(f64, @floatFromInt(i * 3 + 1)));

    try f_amd.solve(b, x_amd);
    try std.testing.expect((try maxResidual(a, x_amd, b)) < 1e-12);
    try f_amd.solveRefined(b, x_amd, 3);
    try f_nat.solveRefined(b, x_nat, 3);
    try std.testing.expect((try maxResidual(a, x_amd, b)) < 1e-13);
    for (x_amd, x_nat) |xa, xn| try std.testing.expect(@abs(xa - xn) < 1e-12);

    // Natural ordering must remain strictly identity permutation (no postordering mutation).
    for (0..n) |i| {
        try std.testing.expectEqual(i, f_nat.symbolic.perm[i]);
        try std.testing.expectEqual(i, f_nat.symbolic.inv_perm[i]);
    }
}
