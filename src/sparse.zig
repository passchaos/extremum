//! Compressed sparse algebra. Symbolic Markowitz/minimum-degree ordering is
//! independent of numeric storage. Factorization currently uses dense workspace;
//! factors, triangular solves, and eta applications use compressed nonzeros.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const Entry = struct { row: usize, col: usize, value: f64 };
pub const CscMatrix = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    ptr: []usize,
    index: []usize,
    value: []f64,
    pub fn init(g: Allocator, rows: usize, cols: usize, entries: []const Entry) !CscMatrix {
        if (cols == std.math.maxInt(usize) or (rows != 0 and cols > std.math.maxInt(usize) / rows)) return error.DimensionOverflow;
        const sorted = try g.dupe(Entry, entries);
        defer g.free(sorted);
        for (sorted) |e| if (e.row >= rows or e.col >= cols or !std.math.isFinite(e.value)) return error.InvalidMatrix;
        std.mem.sort(Entry, sorted, {}, struct {
            fn less(_: void, a: Entry, b: Entry) bool {
                return a.col < b.col or (a.col == b.col and a.row < b.row);
            }
        }.less);
        var count: usize = 0;
        var first: usize = 0;
        while (first < sorted.len) {
            const entry = sorted[first];
            var end = first;
            var sum = @import("certificate.zig").Sum{};
            while (end < sorted.len and sorted[end].row == entry.row and sorted[end].col == entry.col) : (end += 1) sum.add(sorted[end].value, 1);
            const value = sum.exactValue() orelse return error.UnrepresentableCoefficient;
            sorted[count] = .{ .row = entry.row, .col = entry.col, .value = value };
            count += 1;
            first = end;
        }
        var nnz: usize = 0;
        for (sorted[0..count]) |e| if (e.value != 0) {
            nnz += 1;
        };
        const ptr = try g.alloc(usize, cols + 1);
        errdefer g.free(ptr);
        const index = try g.alloc(usize, nnz);
        errdefer g.free(index);
        const value = try g.alloc(f64, nnz);
        errdefer g.free(value);
        @memset(ptr, 0);
        var k: usize = 0;
        for (sorted[0..count]) |e| if (e.value != 0) {
            index[k] = e.row;
            value[k] = e.value;
            ptr[e.col + 1] += 1;
            k += 1;
        };
        for (0..cols) |j| ptr[j + 1] += ptr[j];
        return .{ .allocator = g, .rows = rows, .cols = cols, .ptr = ptr, .index = index, .value = value };
    }
    pub fn fromDense(g: Allocator, rows: usize, cols: usize, a: []const f64) !CscMatrix {
        if (rows != 0 and cols > std.math.maxInt(usize) / rows) return error.DimensionOverflow;
        if (a.len != rows * cols) return error.DimensionMismatch;
        var e: std.ArrayList(Entry) = .empty;
        defer e.deinit(g);
        for (a, 0..) |v, i| if (v != 0) {
            try e.append(g, .{ .row = i / cols, .col = i % cols, .value = v });
        };
        return init(g, rows, cols, e.items);
    }
    pub fn deinit(a: *CscMatrix) void {
        a.allocator.free(a.ptr);
        a.allocator.free(a.index);
        a.allocator.free(a.value);
        a.* = undefined;
    }
    pub fn toDense(a: CscMatrix, g: Allocator) ![]f64 {
        const d = try g.alloc(f64, a.rows * a.cols);
        @memset(d, 0);
        for (0..a.cols) |j| for (a.ptr[j]..a.ptr[j + 1]) |k| {
            d[a.index[k] * a.cols + j] = a.value[k];
        };
        return d;
    }
    pub fn spmv(a: CscMatrix, x: []const f64, y: []f64) !void {
        if (x.len != a.cols or y.len != a.rows) return error.DimensionMismatch;
        @memset(y, 0);
        for (x, 0..) |v, j| for (a.ptr[j]..a.ptr[j + 1]) |k| {
            y[a.index[k]] += a.value[k] * v;
        };
    }
    pub fn transpose(a: CscMatrix, g: Allocator) !CscMatrix {
        const ptr = try g.alloc(usize, a.rows + 1);
        errdefer g.free(ptr);
        const idx = try g.alloc(usize, a.index.len);
        errdefer g.free(idx);
        const val = try g.alloc(f64, a.value.len);
        errdefer g.free(val);
        @memset(ptr, 0);
        for (a.index) |i| ptr[i + 1] += 1;
        for (0..a.rows) |i| ptr[i + 1] += ptr[i];
        const next = try g.dupe(usize, ptr[0..a.rows]);
        defer g.free(next);
        for (0..a.cols) |j| for (a.ptr[j]..a.ptr[j + 1]) |k| {
            const i = a.index[k];
            const pos = next[i];
            idx[pos] = j;
            val[pos] = a.value[k];
            next[i] += 1;
        };
        return .{ .allocator = g, .rows = a.cols, .cols = a.rows, .ptr = ptr, .index = idx, .value = val };
    }
    pub fn columns(a: CscMatrix, g: Allocator, first: usize, end: usize) !CscMatrix {
        if (first > end or end > a.cols) return error.InvalidSlice;
        const ptr = try g.alloc(usize, end - first + 1);
        errdefer g.free(ptr);
        for (ptr, 0..) |*v, j| v.* = a.ptr[first + j] - a.ptr[first];
        const idx = try g.dupe(usize, a.index[a.ptr[first]..a.ptr[end]]);
        errdefer g.free(idx);
        const val = try g.dupe(f64, a.value[a.ptr[first]..a.ptr[end]]);
        return .{ .allocator = g, .rows = a.rows, .cols = end - first, .ptr = ptr, .index = idx, .value = val };
    }
};
pub const CsrMatrix = struct {
    storage: CscMatrix, // CSC of the transpose; contiguous row slices.
    pub fn init(g: Allocator, row_count: usize, cols: usize, entries: []const Entry) !CsrMatrix {
        var a = try CscMatrix.init(g, row_count, cols, entries);
        defer a.deinit();
        return .{ .storage = try a.transpose(g) };
    }
    pub fn deinit(a: *CsrMatrix) void {
        a.storage.deinit();
    }
    pub fn spmv(a: CsrMatrix, x: []const f64, y: []f64) !void {
        const t = a.storage;
        if (x.len != t.rows or y.len != t.cols) return error.DimensionMismatch;
        for (y, 0..) |*v, i| {
            v.* = 0;
            for (t.ptr[i]..t.ptr[i + 1]) |k| v.* += t.value[k] * x[t.index[k]];
        }
    }
    pub fn rows(a: CsrMatrix, g: Allocator, first: usize, end: usize) !CsrMatrix {
        return .{ .storage = try a.storage.columns(g, first, end) };
    }
    pub fn transpose(a: CsrMatrix, g: Allocator) !CsrMatrix {
        return .{ .storage = try a.storage.transpose(g) };
    }
};
fn forward(l: CscMatrix, x: []f64) void {
    for (0..l.cols) |j| for (l.ptr[j]..l.ptr[j + 1]) |k| {
        x[l.index[k]] -= l.value[k] * x[j];
    };
}
fn backwardTranspose(l: CscMatrix, x: []f64) void {
    var j = l.cols;
    while (j > 0) {
        j -= 1;
        for (l.ptr[j]..l.ptr[j + 1]) |k| x[j] -= l.value[k] * x[l.index[k]];
    }
}
pub const SparseLu = struct {
    allocator: Allocator,
    n: usize,
    l: CscMatrix,
    u: CscMatrix,
    row_perm: []usize,
    col_perm: []usize,
    basis: []f64,
    etas: std.ArrayList(Eta) = .empty,
    threshold: f64 = 0.1,
    max_updates: usize = 32,
    refactorizations: usize = 0,
    const Eta = struct { column: usize, d: []f64 };
    pub fn factor(g: Allocator, a: CscMatrix, threshold: f64) !SparseLu {
        if (a.rows != a.cols or threshold <= 0 or threshold > 1) return error.InvalidMatrix;
        const n = a.rows;
        const dense = try a.toDense(g);
        errdefer g.free(dense);
        const d = try g.dupe(f64, dense);
        defer g.free(d);
        const p = try g.alloc(usize, n);
        errdefer g.free(p);
        const q = try g.alloc(usize, n);
        errdefer g.free(q);
        for (0..n) |i| {
            p[i] = i;
            q[i] = i;
        }
        const rc = try g.alloc(usize, n);
        defer g.free(rc);
        const cc = try g.alloc(usize, n);
        defer g.free(cc);
        @memset(rc, 0);
        @memset(cc, 0);
        for (0..n) |i| for (0..n) |j| if (d[i * n + j] != 0) {
            rc[i] += 1;
            cc[j] += 1;
        };
        for (0..n) |k| {
            var pi = k;
            var pj = k;
            var score: usize = std.math.maxInt(usize);
            var best: f64 = 0;
            rows: for (k..n) |i| {
                var max: f64 = 0;
                for (k..n) |j| max = @max(max, @abs(d[i * n + j]));
                for (k..n) |j| {
                    const v = @abs(d[i * n + j]);
                    if (v == 0 or v < threshold * max) continue;
                    const cost = (rc[i] - 1) * (cc[j] - 1);
                    if (cost < score or (cost == score and v > best)) {
                        score = cost;
                        best = v;
                        pi = i;
                        pj = j;
                        if (cost == 0 and v >= 1e-14) break :rows;
                    }
                }
            }
            if (best < 1e-14) return error.Singular;
            for (0..n) |j| std.mem.swap(f64, &d[k * n + j], &d[pi * n + j]);
            std.mem.swap(usize, &p[k], &p[pi]);
            std.mem.swap(usize, &rc[k], &rc[pi]);
            for (0..n) |i| std.mem.swap(f64, &d[i * n + k], &d[i * n + pj]);
            std.mem.swap(usize, &q[k], &q[pj]);
            std.mem.swap(usize, &cc[k], &cc[pj]);
            for (k + 1..n) |j| if (d[k * n + j] != 0) {
                cc[j] -= 1;
            };
            for (k + 1..n) |i| {
                if (d[i * n + k] == 0) continue;
                rc[i] -= 1;
                d[i * n + k] /= d[k * n + k];
                for (k + 1..n) |j| if (d[k * n + j] != 0) {
                    const old = d[i * n + j];
                    d[i * n + j] -= d[i * n + k] * d[k * n + j];
                    if (old == 0 and d[i * n + j] != 0) {
                        rc[i] += 1;
                        cc[j] += 1;
                    } else if (old != 0 and d[i * n + j] == 0) {
                        rc[i] -= 1;
                        cc[j] -= 1;
                    }
                };
            }
            rc[k] = 0;
            cc[k] = 0;
        }
        var le: std.ArrayList(Entry) = .empty;
        defer le.deinit(g);
        var ue: std.ArrayList(Entry) = .empty;
        defer ue.deinit(g);
        for (0..n) |i| for (0..n) |j| {
            if (i > j and d[i * n + j] != 0) try le.append(g, .{ .row = i, .col = j, .value = d[i * n + j] });
            if (i <= j and d[i * n + j] != 0) try ue.append(g, .{ .row = i, .col = j, .value = d[i * n + j] });
        };
        var l = try CscMatrix.init(g, n, n, le.items);
        errdefer l.deinit();
        const u = try CscMatrix.init(g, n, n, ue.items);
        return .{ .allocator = g, .n = n, .l = l, .u = u, .row_perm = p, .col_perm = q, .basis = dense, .threshold = threshold };
    }
    pub fn deinit(f: *SparseLu) void {
        for (f.etas.items) |e| f.allocator.free(e.d);
        f.etas.deinit(f.allocator);
        f.l.deinit();
        f.u.deinit();
        f.allocator.free(f.row_perm);
        f.allocator.free(f.col_perm);
        f.allocator.free(f.basis);
        f.* = undefined;
    }
    pub fn ftran(f: SparseLu, b: []const f64, x: []f64) !void {
        if (b.len != f.n or x.len != f.n) return error.DimensionMismatch;
        const w = try f.allocator.alloc(f64, f.n);
        defer f.allocator.free(w);
        for (w, 0..) |*v, i| v.* = b[f.row_perm[i]];
        forward(f.l, w);
        var j = f.n;
        while (j > 0) {
            j -= 1;
            const end = f.u.ptr[j + 1];
            w[j] /= f.u.value[end - 1];
            for (f.u.ptr[j]..end - 1) |k| w[f.u.index[k]] -= f.u.value[k] * w[j];
        }
        for (w, 0..) |v, i| x[f.col_perm[i]] = v;
        for (f.etas.items) |e| {
            const t = x[e.column] / e.d[e.column];
            for (x, 0..) |*v, i| if (i != e.column) {
                v.* -= e.d[i] * t;
            };
            x[e.column] = t;
        }
    }
    pub fn btran(f: SparseLu, b: []const f64, x: []f64) !void {
        if (b.len != f.n or x.len != f.n) return error.DimensionMismatch;
        const w = try f.allocator.dupe(f64, b);
        defer f.allocator.free(w);
        var eidx = f.etas.items.len;
        while (eidx > 0) {
            eidx -= 1;
            const e = f.etas.items[eidx];
            var t = w[e.column];
            for (w, 0..) |v, i| if (i != e.column) {
                t -= e.d[i] * v;
            };
            w[e.column] = t / e.d[e.column];
        }
        for (0..f.n) |i| x[i] = w[f.col_perm[i]];
        for (0..f.n) |j| {
            const end = f.u.ptr[j + 1];
            for (f.u.ptr[j]..end - 1) |k| x[j] -= f.u.value[k] * x[f.u.index[k]];
            x[j] /= f.u.value[end - 1];
        }
        backwardTranspose(f.l, x);
        @memcpy(w, x);
        for (w, 0..) |v, i| x[f.row_perm[i]] = v;
    }
    /// Product-form (eta) basis update B_new = B E. Automatic numeric refactor.
    pub fn update(f: *SparseLu, column: usize, d: []const f64) !void {
        if (column >= f.n or d.len != f.n or @abs(d[column]) < 1e-12) return error.Singular;
        const owned = try f.allocator.dupe(f64, d);
        var transferred = false;
        errdefer if (!transferred) f.allocator.free(owned);
        try f.etas.ensureUnusedCapacity(f.allocator, 1);
        const col = try f.allocator.alloc(f64, f.n);
        defer f.allocator.free(col);
        @memset(col, 0);
        for (0..f.n) |i| for (d, 0..) |v, j| {
            col[i] += f.basis[i * f.n + j] * v;
        };
        for (col, 0..) |v, i| f.basis[i * f.n + column] = v;
        f.etas.appendAssumeCapacity(.{ .column = column, .d = owned });
        transferred = true;
        // Failed OOM refactor leaves a valid updated factor with its eta retained.
        if (f.etas.items.len >= f.max_updates) {
            var a = try CscMatrix.fromDense(f.allocator, f.n, f.n, f.basis);
            defer a.deinit();
            var fresh = try factor(f.allocator, a, f.threshold);
            fresh.max_updates = f.max_updates;
            fresh.refactorizations = f.refactorizations + 1;
            f.deinit();
            f.* = fresh;
        }
    }
};
pub const SparseLdlt = struct {
    allocator: Allocator,
    n: usize,
    l: CscMatrix,
    d: []f64,
    permutation: []usize,
    /// Exact minimum-degree symbolic elimination; 1x1 pivots support SPD and
    /// quasi-definite systems. General indefinite matrices may require 2x2 pivots.
    pub fn factor(g: Allocator, a: CscMatrix) !SparseLdlt {
        if (a.rows != a.cols) return error.InvalidMatrix;
        const n = a.rows;
        const dense = try a.toDense(g);
        defer g.free(dense);
        for (0..n) |i| for (0..n) |j| if (@abs(dense[i * n + j] - dense[j * n + i]) > 1e-10) {
            return error.NotSymmetric;
        };
        const graph = try g.alloc(bool, n * n);
        defer g.free(graph);
        for (dense, 0..) |v, k| graph[k] = v != 0;
        const used = try g.alloc(bool, n);
        defer g.free(used);
        @memset(used, false);
        const p = try g.alloc(usize, n);
        errdefer g.free(p);
        const degree = try g.alloc(usize, n);
        defer g.free(degree);
        @memset(degree, 0);
        for (0..n) |i| for (0..n) |j| if (i != j and graph[i * n + j]) {
            degree[i] += 1;
        };
        for (0..n) |k| {
            var best: usize = std.math.maxInt(usize);
            var v: usize = 0;
            for (0..n) |i| if (!used[i] and degree[i] < best) {
                best = degree[i];
                v = i;
            };
            p[k] = v;
            used[v] = true;
            for (0..n) |i| if (!used[i] and graph[v * n + i]) {
                degree[i] -= 1;
                for (i + 1..n) |j| if (!used[j] and graph[v * n + j] and !graph[i * n + j]) {
                    graph[i * n + j] = true;
                    graph[j * n + i] = true;
                    degree[i] += 1;
                    degree[j] += 1;
                };
            };
        }
        const ld = try g.alloc(f64, n * n);
        defer g.free(ld);
        @memset(ld, 0);
        for (0..n) |i| for (0..i + 1) |j| {
            ld[i * n + j] = dense[p[i] * n + p[j]];
        };
        const diag = try g.alloc(f64, n);
        errdefer g.free(diag);
        for (0..n) |j| {
            const pivot = ld[j * n + j];
            if (!std.math.isFinite(pivot) or @abs(pivot) < 1e-14) return error.Singular;
            diag[j] = pivot;
            ld[j * n + j] = 0;
            for (j + 1..n) |i| ld[i * n + j] /= pivot;
            for (j + 1..n) |i| if (ld[i * n + j] != 0) {
                const value = ld[i * n + j] * pivot;
                for (j + 1..i + 1) |k| if (ld[k * n + j] != 0) {
                    ld[i * n + k] -= value * ld[k * n + j];
                };
            };
        }
        const l = try CscMatrix.fromDense(g, n, n, ld);
        return .{ .allocator = g, .n = n, .l = l, .d = diag, .permutation = p };
    }
    pub fn deinit(f: *SparseLdlt) void {
        f.l.deinit();
        f.allocator.free(f.d);
        f.allocator.free(f.permutation);
        f.* = undefined;
    }
    pub fn solve(f: SparseLdlt, b: []const f64, x: []f64) !void {
        if (b.len != f.n or x.len != f.n) return error.DimensionMismatch;
        const w = try f.allocator.alloc(f64, f.n);
        defer f.allocator.free(w);
        for (w, 0..) |*v, i| v.* = b[f.permutation[i]];
        forward(f.l, w);
        for (w, f.d) |*v, d| v.* /= d;
        backwardTranspose(f.l, w);
        for (w, 0..) |v, i| x[f.permutation[i]] = v;
    }
};
