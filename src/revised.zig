//! Sparse revised primal/dual simplex. Two-phase artificial feasibility; eta
//! updates and automatic Markowitz refactors. Dense dictionary remains fallback.
const std = @import("std");
const cert = @import("certificate.zig");
const sparse = @import("sparse.zig");
const api = @import("simplex.zig");
const Allocator = std.mem.Allocator;
const Engine = struct {
    g: Allocator,
    p: cert.Problem,
    o: api.Options,
    a: sparse.CscMatrix,
    sign: []f64,
    basic: []i64,
    xb: []f64,
    lu: sparse.SparseLu,
    cost: []f64,
    y: []f64,
    rc: []f64,
    weights: []f64,
    d: []f64,
    row: []f64,
    work: []f64,
    iterations: usize = 0,
    entering: ?usize = null,
    farkas_row: bool = false,
    fn column(e: Engine, j: usize, out: []f64) void {
        @memset(out, 0);
        for (e.a.ptr[j]..e.a.ptr[j + 1]) |k| out[e.a.index[k]] = e.a.value[k];
    }
    fn dot(e: Engine, j: usize, v: []const f64) f64 {
        var s: f64 = 0;
        for (e.a.ptr[j]..e.a.ptr[j + 1]) |k| s += e.a.value[k] * v[e.a.index[k]];
        return s;
    }
    fn basicColumn(e: Engine, j: usize) bool {
        for (e.basic) |b| if (b == j) return true;
        return false;
    }
    fn prices(e: *Engine, limit: usize) !void {
        for (e.basic, 0..) |b, i| e.work[i] = e.cost[@intCast(b)];
        try e.lu.btran(e.work, e.y);
        for (0..limit) |j| e.rc[j] = e.cost[j] - e.dot(j, e.y);
    }
    fn pivot(e: *Engine, r: usize, j: usize, theta: f64) !void {
        const old: @TypeOf(j) = @intCast(e.basic[r]);
        const pivot_value = e.d[r];
        // Devex reference-space update using the transformed pivot row.
        @memset(e.work, 0);
        e.work[r] = 1;
        try e.lu.btran(e.work, e.row);
        const weight = e.weights[j] / (pivot_value * pivot_value);
        for (e.weights, 0..) |*w, k| if (!e.basicColumn(k) and k != j) {
            const a = e.dot(k, e.row);
            w.* = @max(w.*, a * a * weight);
        };
        e.weights[old] = @max(1, weight);
        try e.lu.update(r, e.d);
        for (e.xb, e.d) |*v, d| v.* -= theta * d;
        e.xb[r] = theta;
        e.basic[r] = @intCast(j);
        e.iterations += 1;
    }
    fn primal(e: *Engine, limit: usize) !api.Status {
        while (e.iterations < e.o.max_iterations) {
            try e.prices(limit);
            var entering: ?usize = null;
            var best: f64 = 0;
            const bland = e.o.pricing == .bland or e.iterations % 32 == 31;
            for (0..limit) |j| {
                if (e.basicColumn(j) or e.rc[j] >= -e.o.tolerance) continue;
                var weight = if (bland) @as(f64, 1) else e.weights[j];
                if (e.o.pricing == .steepest_edge and !bland) {
                    e.column(j, e.work);
                    try e.lu.ftran(e.work, e.d);
                    weight = 1;
                    for (e.d) |v| weight += v * v;
                }
                const score = e.rc[j] / @sqrt(weight);
                if (entering == null or (bland and j < entering.?) or (!bland and score < best)) {
                    entering = j;
                    best = score;
                }
            }
            if (entering == null) return .optimal;
            const j = entering.?;
            e.column(j, e.work);
            try e.lu.ftran(e.work, e.d);
            var harris = std.math.inf(f64);
            for (e.d, e.xb) |d, x| if (d > e.o.tolerance) {
                harris = @min(harris, (x + e.o.tolerance) / d);
            };
            var leaving: ?usize = null;
            var theta = std.math.inf(f64);
            for (e.d, e.xb, 0..) |d, x, i| {
                if (d <= e.o.tolerance) continue;
                const ratio = @max(0, x) / d;
                if (ratio > harris) continue;
                if (leaving == null or ratio < theta - e.o.tolerance or (@abs(ratio - theta) <= e.o.tolerance and e.basic[i] < e.basic[leaving.?])) {
                    leaving = i;
                    theta = ratio;
                }
            }
            if (leaving == null) {
                e.entering = j;
                return .unbounded;
            }
            try e.pivot(leaving.?, j, theta);
        }
        return .iteration_limit;
    }
    fn dual(e: *Engine, limit: usize) !api.Status {
        while (e.iterations < e.o.max_iterations) {
            try e.prices(limit);
            var r: ?usize = null;
            var best: f64 = 0;
            for (e.xb, 0..) |x, i| if (x < -e.o.tolerance) {
                const score = x / @sqrt(@max(1, e.weights[@intCast(e.basic[i])]));
                if (r == null or score < best) {
                    r = i;
                    best = score;
                }
            };
            if (r == null) return .optimal;
            @memset(e.work, 0);
            e.work[r.?] = 1;
            try e.lu.btran(e.work, e.row);
            var j: ?usize = null;
            var ratio = std.math.inf(f64);
            for (0..limit) |k| {
                if (e.basicColumn(k)) continue;
                const a = e.dot(k, e.row);
                if (a >= -e.o.tolerance) continue;
                const v = e.rc[k] / (-a);
                if (j == null or v < ratio - e.o.tolerance or (@abs(v - ratio) <= e.o.tolerance and k < j.?)) {
                    j = k;
                    ratio = v;
                }
            }
            if (j == null) {
                e.farkas_row = true;
                return .infeasible;
            }
            e.column(j.?, e.work);
            try e.lu.ftran(e.work, e.d);
            try e.pivot(r.?, j.?, e.xb[r.?] / e.d[r.?]);
        }
        return .iteration_limit;
    }
};
pub fn solve(g: Allocator, p: cert.Problem, o: api.Options, warm: ?*const api.Basis) !api.Solution {
    if (!p.valid() or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidProblem;
    const n = p.n;
    const m = p.m;
    const sign = try g.alloc(f64, m);
    defer g.free(sign);
    var restore = false;
    if (warm) |w| if (w.n == n and w.m == m and w.tableau.len == 0 and w.row_sign.len == m and w.basic.len == m and w.signature == api.signature(p)) {
        restore = true;
    };
    var arts: usize = 0;
    for (sign, p.b, 0..) |*s, b, i| {
        s.* = if (restore) warm.?.row_sign[i] else if (b < 0) @as(f64, -1) else 1;
        if (s.* != 1 and s.* != -1) return error.InvalidBasis;
        if (s.* < 0) arts += 1;
    }
    const total = n + m + arts;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (0..m) |i| for (0..n) |j| if (p.a[i * n + j] != 0) {
        try entries.append(g, .{ .row = i, .col = j, .value = sign[i] * p.a[i * n + j] });
    };
    const basic = try g.alloc(i64, m);
    defer g.free(basic);
    var artificial = n + m;
    for (0..m) |i| {
        try entries.append(g, .{ .row = i, .col = n + i, .value = sign[i] });
        basic[i] = @intCast(n + i);
        if (sign[i] < 0) {
            try entries.append(g, .{ .row = i, .col = artificial, .value = 1 });
            basic[i] = @intCast(artificial);
            artificial += 1;
        }
    }
    var a = try sparse.CscMatrix.init(g, m, total, entries.items);
    defer a.deinit();
    if (restore) @memcpy(basic, warm.?.basic);
    entries.clearRetainingCapacity();
    for (basic, 0..) |b, j| {
        if (b < 0 or b >= total) return error.InvalidBasis;
        const col: @TypeOf(n) = @intCast(b);
        for (a.ptr[col]..a.ptr[col + 1]) |k| try entries.append(g, .{ .row = a.index[k], .col = j, .value = a.value[k] });
    }
    var basis_matrix = try sparse.CscMatrix.init(g, m, m, entries.items);
    defer basis_matrix.deinit();
    var lu = try sparse.SparseLu.factor(g, basis_matrix, 0.1);
    defer lu.deinit();
    const xb = try g.alloc(f64, m);
    defer g.free(xb);
    const cost = try g.alloc(f64, total);
    defer g.free(cost);
    @memset(cost, 0);
    const y = try g.alloc(f64, m);
    defer g.free(y);
    const rc = try g.alloc(f64, total);
    defer g.free(rc);
    const weights = try g.alloc(f64, total);
    defer g.free(weights);
    @memset(weights, 1);
    const d = try g.alloc(f64, m);
    defer g.free(d);
    const row = try g.alloc(f64, m);
    defer g.free(row);
    const work = try g.alloc(f64, m);
    defer g.free(work);
    for (work, p.b, sign) |*v, b, s| v.* = s * b;
    try lu.ftran(work, xb);
    var e = Engine{ .g = g, .p = p, .o = o, .a = a, .sign = sign, .basic = basic, .xb = xb, .lu = lu, .cost = cost, .y = y, .rc = rc, .weights = weights, .d = d, .row = row, .work = work };
    // Engine owns a shallow factor view; synchronize before the outer deinit.
    defer lu = e.lu;
    var status: api.Status = .optimal;
    if (!restore and arts > 0) {
        @memset(cost[n + m ..], 1);
        status = try e.primal(total);
        if (status == .optimal) {
            var value: f64 = 0;
            for (basic, xb) |b, x| if (b >= n + m) {
                value += x;
            };
            if (value > o.tolerance) status = .infeasible;
        }
        if (status == .optimal) for (basic, 0..) |b, r| if (b >= n + m) {
            for (0..n + m) |j| if (!e.basicColumn(j)) {
                e.column(j, work);
                try e.lu.ftran(work, d);
                if (@abs(d[r]) > o.tolerance) {
                    try e.pivot(r, j, 0);
                    break;
                }
            };
        };
    }
    if (status == .optimal) {
        @memset(cost, 0);
        @memcpy(cost[0..n], p.c);
        if (restore) {
            try e.prices(n + m);
            var dual_ok = true;
            for (rc[0 .. n + m], 0..) |v, j| if (!e.basicColumn(j) and v < -o.tolerance) {
                dual_ok = false;
            };
            if (dual_ok) status = try e.dual(n + m) else return error.InvalidBasis;
        }
        if (status == .optimal) status = try e.primal(n + m);
    }
    const x = try g.alloc(f64, n);
    errdefer g.free(x);
    @memset(x, 0);
    const dual = try g.alloc(f64, m);
    errdefer g.free(dual);
    @memset(dual, 0);
    const reduced = try g.dupe(f64, p.c);
    errdefer g.free(reduced);
    const farkas = try g.alloc(f64, if (status == .infeasible) m else 0);
    errdefer g.free(farkas);
    const ray = try g.alloc(f64, if (status == .unbounded) n else 0);
    errdefer g.free(ray);
    @memset(ray, 0);
    for (basic, xb) |b, v| if (b < n) {
        x[@intCast(b)] = v;
    };
    var obj: f64 = 0;
    for (x, p.c) |v, c| obj += v * c;
    if (status == .optimal or status == .unbounded) {
        try e.prices(n + m);
        for (dual, y, sign) |*v, w, s| v.* = w * s;
        @memcpy(reduced, rc[0..n]);
    }
    if (status == .infeasible) for (farkas, 0..) |*v, i| {
        v.* = sign[i] * (if (e.farkas_row) row[i] else -y[i]);
    };
    if (e.entering) |j| {
        if (j < n) ray[j] = 1;
        for (basic, d) |b, v| if (b < n) {
            ray[@intCast(b)] = -v;
        };
    }
    var snapshot: ?api.Basis = null;
    if (status == .optimal) {
        const bb = try g.dupe(i64, basic);
        errdefer g.free(bb);
        const rhs = try g.dupe(f64, p.b);
        errdefer g.free(rhs);
        const signs = try g.dupe(f64, sign);
        snapshot = .{ .allocator = g, .n = n, .m = m, .tableau = &.{}, .basic = bb, .nonbasic = &.{}, .rhs = rhs, .signature = api.signature(p), .row_sign = signs };
    }
    return .{ .allocator = g, .status = status, .objective = obj, .x = x, .y = dual, .rc = reduced, .farkas = farkas, .ray = ray, .iterations = e.iterations, .basis = snapshot };
}
