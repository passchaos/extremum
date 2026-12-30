//! CPU ADMM with cached LDL normal-equation factors, adaptive rho, optional
//! column Ruiz equilibration and QP active-KKT polishing. Cone projections use
//! the true Euclidean Coulomb cone, not independent component clamping.
const std = @import("std");
const model = @import("model.zig");
const sparse = @import("sparse.zig");
const Allocator = std.mem.Allocator;
fn finite(values: []const f64) bool {
    for (values) |v| if (!std.math.isFinite(v)) return false;
    return true;
}
pub const Options = struct { tolerance: f64 = 1e-9, max_iterations: usize = 30000, rho: f64 = 1, sigma: f64 = 1e-7, adaptive_rho: bool = true, scaling: bool = true, polish: bool = true };
pub const Status = enum { optimal, iteration_limit };
pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    x: []f64,
    y: []f64,
    objective: f64,
    iterations: usize,
    primal_residual: f64,
    dual_residual: f64,
    refactorizations: usize,
    polished: bool,
    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.allocator.free(s.y);
        s.* = undefined;
    }
};
pub fn projectSoc(v: [3]f64) [3]f64 {
    return projectFriction(v, 1);
}
pub fn projectFriction(v: [3]f64, mu: f64) [3]f64 {
    const norm = @sqrt(v[1] * v[1] + v[2] * v[2]);
    if (v[0] >= 0 and norm <= mu * v[0]) return v;
    if (v[0] + mu * norm <= 0) return .{ 0, 0, 0 };
    const normal = (v[0] + mu * norm) / (1 + mu * mu);
    const scale = if (norm > 0) mu * normal / norm else 0;
    return .{ normal, scale * v[1], scale * v[2] };
}
const Data = struct {
    g: Allocator,
    n: usize,
    m: usize,
    p: []f64,
    q: []f64,
    a: []f64,
    l: []f64,
    u: []f64,
    scale: []f64,
    a_sparse: sparse.CscMatrix,
    p_sparse: sparse.CscMatrix,
    a_rows: sparse.CsrMatrix,
    cone_start: usize,
    cones: []const model.Cone,
    fn init(mod: *const model.Model, o: Options) !Data {
        const g = mod.allocator;
        const n = mod.variables.items.len;
        const start = n + mod.constraints.items.len;
        const m = start + 3 * mod.cones.items.len;
        const p = try g.alloc(f64, n * n);
        errdefer g.free(p);
        @memset(p, 0);
        for (mod.quadratic.items) |e| {
            if (e.row >= n or e.col >= n or !std.math.isFinite(e.value)) return error.InvalidTerm;
            if (e.value == 0) continue;
            if (p[e.row * n + e.col] != 0) return error.DuplicateQuadraticEntry;
            p[e.row * n + e.col] = e.value;
        }
        const q = try g.alloc(f64, n);
        errdefer g.free(q);
        const a = try g.alloc(f64, m * n);
        errdefer g.free(a);
        @memset(a, 0);
        const l = try g.alloc(f64, m);
        errdefer g.free(l);
        const u = try g.alloc(f64, m);
        errdefer g.free(u);
        const scale = try g.alloc(f64, n);
        errdefer g.free(scale);
        @memset(scale, 1);
        for (mod.variables.items, 0..) |v, j| {
            if (!std.math.isFinite(v.cost) or std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == model.inf or v.upper == -model.inf) return error.InvalidBounds;
            q[j] = v.cost;
            a[j * n + j] = 1;
            l[j] = v.lower;
            u[j] = v.upper;
            if (v.lower > v.upper) return error.InfeasibleBounds;
        }
        for (mod.constraints.items, 0..) |r, i| {
            if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf) return error.InvalidBounds;
            l[n + i] = r.lower;
            u[n + i] = r.upper;
            for (r.terms) |t| {
                if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
                a[(n + i) * n + t.variable] += t.coefficient;
            }
            if (r.lower > r.upper) return error.InfeasibleBounds;
        }
        for (mod.cones.items, 0..) |c, i| {
            const row = start + 3 * i;
            a[row * n + c.normal] = 1;
            a[(row + 1) * n + c.tangent1] = 1;
            a[(row + 2) * n + c.tangent2] = 1;
            l[row] = 0;
            u[row] = model.inf;
            l[row + 1] = -model.inf;
            u[row + 1] = model.inf;
            l[row + 2] = -model.inf;
            u[row + 2] = model.inf;
        }
        // Certify the ORIGINAL Hessian before equilibration or ADMM regularization.
        try @import("curvature.zig").ensurePsd(g, n, p);
        // Column Ruiz equilibration, preserving all cone-coordinate geometry.
        if (o.scaling) for (0..5) |_| {
            for (0..n) |j| {
                var norm: f64 = 1e-6;
                for (0..n) |i| norm = @max(norm, @abs(p[i * n + j]));
                for (0..m) |i| norm = @max(norm, @abs(a[i * n + j]));
                const s = 1 / @sqrt(norm);
                scale[j] *= s;
                q[j] *= s;
                for (0..n) |i| {
                    p[i * n + j] *= s;
                    p[j * n + i] *= s;
                }
                for (0..m) |i| a[i * n + j] *= s;
            }
        };
        var ac = try sparse.CscMatrix.fromDense(g, m, n, a);
        errdefer ac.deinit();
        var pc = try sparse.CscMatrix.fromDense(g, n, n, p);
        errdefer pc.deinit();
        const ar = sparse.CsrMatrix{ .storage = try ac.transpose(g) };
        return .{ .a_sparse = ac, .p_sparse = pc, .a_rows = ar, .g = g, .n = n, .m = m, .p = p, .q = q, .a = a, .l = l, .u = u, .scale = scale, .cone_start = start, .cones = mod.cones.items };
    }
    fn deinit(d: *Data) void {
        d.a_sparse.deinit();
        d.p_sparse.deinit();
        d.a_rows.deinit();
        d.g.free(d.p);
        d.g.free(d.q);
        d.g.free(d.a);
        d.g.free(d.l);
        d.g.free(d.u);
        d.g.free(d.scale);
    }
    fn project(d: Data, z: []f64) void {
        for (0..d.cone_start) |i| z[i] = @max(d.l[i], @min(d.u[i], z[i]));
        for (d.cones, 0..) |c, i| {
            const r = d.cone_start + 3 * i;
            const v = projectFriction(.{ z[r], z[r + 1], z[r + 2] }, c.mu);
            @memcpy(z[r .. r + 3], &v);
        }
    }
    fn factor(d: Data, rho: f64, sigma: f64) !sparse.SparseLdlt {
        const k = try d.g.dupe(f64, d.p);
        defer d.g.free(k);
        for (0..d.n) |i| k[i * d.n + i] += sigma;
        const rows = d.a_rows.storage;
        for (0..d.m) |r| for (rows.ptr[r]..rows.ptr[r + 1]) |i| for (rows.ptr[r]..rows.ptr[r + 1]) |j| {
            k[rows.index[i] * d.n + rows.index[j]] += rho * rows.value[i] * rows.value[j];
        };
        var a = try sparse.CscMatrix.fromDense(d.g, d.n, d.n, k);
        defer a.deinit();
        return sparse.SparseLdlt.factor(d.g, a);
    }
    fn multiply(d: Data, x: []const f64, ax: []f64) void {
        const rows = d.a_rows.storage;
        for (ax, 0..) |*v, i| {
            v.* = 0;
            for (rows.ptr[i]..rows.ptr[i + 1]) |k| v.* += rows.value[k] * x[rows.index[k]];
        }
    }
    fn residual(d: Data, x: []const f64, y: []const f64, z: []const f64, ax: []const f64) [2]f64 {
        if (!finite(x) or !finite(y) or !finite(z) or !finite(ax)) return .{ model.inf, model.inf };
        var pri: f64 = 0;
        var dual: f64 = 0;
        for (z, ax) |v, w| pri = @max(pri, @abs(v - w));
        for (0..d.n) |j| {
            var s = d.q[j];
            for (d.p_sparse.ptr[j]..d.p_sparse.ptr[j + 1]) |k| s += d.p_sparse.value[k] * x[d.p_sparse.index[k]];
            for (d.a_sparse.ptr[j]..d.a_sparse.ptr[j + 1]) |k| s += d.a_sparse.value[k] * y[d.a_sparse.index[k]];
            if (!std.math.isFinite(s)) return .{ model.inf, model.inf };
            dual = @max(dual, @abs(s) / d.scale[j]);
        }
        return .{ pri, dual };
    }
    fn polish(d: Data, x: []f64, y: []f64, z: []f64, ax: []f64, tol: f64) !bool {
        if (d.cones.len != 0) return false;
        var active: std.ArrayList(usize) = .empty;
        defer active.deinit(d.g);
        var rhs: std.ArrayList(f64) = .empty;
        defer rhs.deinit(d.g);
        for (z, 0..) |v, i| {
            var bound: ?f64 = null;
            if (d.l[i] == d.u[i]) bound = d.l[i] else if (std.math.isFinite(d.l[i]) and v < d.l[i] + 1e-5 and y[i] < -1e-7) bound = d.l[i] else if (std.math.isFinite(d.u[i]) and v > d.u[i] - 1e-5 and y[i] > 1e-7) bound = d.u[i];
            if (bound) |b| {
                try active.append(d.g, i);
                try rhs.append(d.g, b);
            }
        }
        const n = d.n + active.items.len;
        const k = try d.g.alloc(f64, n * n);
        defer d.g.free(k);
        @memset(k, 0);
        const b = try d.g.alloc(f64, n);
        defer d.g.free(b);
        for (0..d.n) |i| {
            b[i] = -d.q[i];
            for (0..d.n) |j| k[i * n + j] = d.p[i * d.n + j];
        }
        for (active.items, rhs.items, 0..) |r, bound, i| {
            b[d.n + i] = bound;
            for (0..d.n) |j| {
                k[j * n + d.n + i] = d.a[r * d.n + j];
                k[(d.n + i) * n + j] = d.a[r * d.n + j];
            }
        }
        var mat = try sparse.CscMatrix.fromDense(d.g, n, n, k);
        defer mat.deinit();
        var lu = sparse.SparseLu.factor(d.g, mat, 0.1) catch |err| {
            if (err == error.Singular) return false;
            return err;
        };
        defer lu.deinit();
        const solution = try d.g.alloc(f64, n);
        defer d.g.free(solution);
        try lu.ftran(b, solution);
        const py = try d.g.alloc(f64, d.m);
        defer d.g.free(py);
        @memset(py, 0);
        for (active.items, 0..) |r, i| py[r] = solution[d.n + i];
        const pax = try d.g.alloc(f64, d.m);
        defer d.g.free(pax);
        d.multiply(solution[0..d.n], pax);
        const pz = try d.g.dupe(f64, pax);
        defer d.g.free(pz);
        d.project(pz);
        const res = d.residual(solution[0..d.n], py, pz, pax);
        for (py, pax, d.l, d.u) |v, a, l, u| {
            if (v < -tol and @abs(a - l) > tol) return false;
            if (v > tol and @abs(a - u) > tol) return false;
        }
        if (res[0] > tol or res[1] > tol) return false;
        @memcpy(x, solution[0..d.n]);
        @memcpy(y, py);
        @memcpy(ax, pax);
        @memcpy(z, pz);
        return true;
    }
};
pub fn solve(mod: *const model.Model, o: Options) !Solution {
    if (o.max_iterations == 0 or !std.math.isFinite(o.rho) or o.rho <= 0 or !std.math.isFinite(o.sigma) or o.sigma <= 0 or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidOptions;
    const g = mod.allocator;
    var d = try Data.init(mod, o);
    defer d.deinit();
    const x = try g.alloc(f64, d.n);
    errdefer g.free(x);
    @memset(x, 0);
    const y = try g.alloc(f64, d.m);
    errdefer g.free(y);
    @memset(y, 0);
    const z = try g.alloc(f64, d.m);
    defer g.free(z);
    @memset(z, 0);
    d.project(z);
    const ax = try g.alloc(f64, d.m);
    defer g.free(ax);
    const b = try g.alloc(f64, d.n);
    defer g.free(b);
    const next = try g.alloc(f64, d.n);
    defer g.free(next);
    var rho = o.rho;
    var f = try d.factor(rho, o.sigma);
    defer f.deinit();
    var refs: usize = 1;
    var iterations: usize = 0;
    var res = [_]f64{ model.inf, model.inf };
    while (iterations < o.max_iterations) {
        for (b, 0..) |*v, j| {
            v.* = o.sigma * x[j] - d.q[j];
            for (d.a_sparse.ptr[j]..d.a_sparse.ptr[j + 1]) |k| {
                const i = d.a_sparse.index[k];
                v.* += d.a_sparse.value[k] * (rho * z[i] - y[i]);
            }
        }
        if (!finite(b)) return error.NumericOverflow;
        try f.solve(b, next);
        if (!finite(next)) return error.NumericOverflow;
        @memcpy(x, next);
        d.multiply(x, ax);
        for (z, ax, y) |*v, a, w| v.* = a + w / rho;
        d.project(z);
        for (y, ax, z) |*v, a, w| v.* += rho * (a - w);
        if (!finite(ax) or !finite(z) or !finite(y)) return error.NumericOverflow;
        iterations += 1;
        res = d.residual(x, y, z, ax);
        if (res[0] <= o.tolerance and res[1] <= o.tolerance) break;
        if (o.adaptive_rho and iterations % 100 == 0) {
            var updated = rho;
            if (res[0] > 10 * res[1]) updated = @min(1e6, 2 * rho) else if (res[1] > 10 * res[0]) updated = @max(1e-6, rho / 2);
            if (updated != rho) {
                const fresh = try d.factor(updated, o.sigma);
                f.deinit();
                f = fresh;
                rho = updated;
                refs += 1;
            }
        }
    }
    const polished = if (o.polish) try d.polish(x, y, z, ax, @max(o.tolerance, 1e-10)) else false;
    res = d.residual(x, y, z, ax);
    for (x, d.scale) |*v, s| v.* *= s;
    var obj = mod.objective_offset;
    for (x, mod.variables.items) |v, q| obj += v * q.cost;
    for (mod.quadratic.items) |e| obj += 0.5 * x[e.row] * e.value * x[e.col];
    if (!finite(x) or !finite(y) or !std.math.isFinite(obj)) return error.NumericOverflow;
    return .{ .allocator = g, .status = if (res[0] <= o.tolerance and res[1] <= o.tolerance) .optimal else .iteration_limit, .x = x, .y = y, .objective = obj, .iterations = iterations, .primal_residual = res[0], .dual_residual = res[1], .refactorizations = refs, .polished = polished };
}
