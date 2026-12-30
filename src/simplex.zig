//! Deterministic two-phase simplex for canonical min c'x, Ax<=b, x>=0.
//! Sparse revised primal/dual is the default; a dense dictionary is retained for
//! reference verification and root GMI separation. Snapshots support RHS changes.
const std = @import("std");
const cert = @import("certificate.zig");
const Allocator = std.mem.Allocator;
pub const Status = enum { optimal, infeasible, unbounded, iteration_limit };
pub const Pricing = enum { bland, devex, steepest_edge };
pub const Algorithm = enum { revised, dictionary };
pub const Options = struct { algorithm: Algorithm = .revised, tolerance: f64 = 1e-9, max_iterations: usize = 100000, pricing: Pricing = .devex };
pub const Basis = struct {
    allocator: Allocator,
    n: usize,
    m: usize,
    tableau: []f64,
    basic: []i64,
    nonbasic: []i64,
    rhs: []f64,
    signature: u64,
    row_sign: []f64,
    pub fn deinit(b: *Basis) void {
        b.allocator.free(b.tableau);
        b.allocator.free(b.basic);
        b.allocator.free(b.nonbasic);
        b.allocator.free(b.rhs);
        b.allocator.free(b.row_sign);
        b.* = undefined;
    }
    pub fn clone(b: Basis, g: Allocator) !Basis {
        const t = try g.dupe(f64, b.tableau);
        errdefer g.free(t);
        const v = try g.dupe(i64, b.basic);
        errdefer g.free(v);
        const w = try g.dupe(i64, b.nonbasic);
        errdefer g.free(w);
        const r = try g.dupe(f64, b.rhs);
        errdefer g.free(r);
        const signs = try g.dupe(f64, b.row_sign);
        return .{ .allocator = g, .n = b.n, .m = b.m, .tableau = t, .basic = v, .nonbasic = w, .rhs = r, .signature = b.signature, .row_sign = signs };
    }
};
pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    objective: f64,
    x: []f64,
    y: []f64,
    rc: []f64,
    farkas: []f64,
    ray: []f64,
    iterations: usize,
    basis: ?Basis = null,
    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.allocator.free(s.y);
        s.allocator.free(s.rc);
        s.allocator.free(s.farkas);
        s.allocator.free(s.ray);
        if (s.basis) |*b| b.deinit();
        s.* = undefined;
    }
};
const Engine = struct {
    g: Allocator,
    p: cert.Problem,
    o: Options,
    d: []f64,
    b: []i64,
    v: []i64,
    iterations: usize = 0,
    ray_col: ?usize = null,
    farkas_row: ?usize = null,
    fn at(e: Engine, i: usize, j: usize) *f64 {
        return &e.d[i * (e.p.n + 2) + j];
    }
    fn pivot(e: *Engine, r: usize, s: usize) void {
        const m = e.p.m;
        const n = e.p.n;
        const inv = 1 / e.at(r, s).*;
        for (0..m + 2) |i| if (i != r) {
            const coeff = e.at(i, s).*;
            for (0..n + 2) |j| if (j != s) {
                e.at(i, j).* -= (e.at(r, j).* * coeff) * inv;
            };
        };
        for (0..n + 2) |j| if (j != s) {
            e.at(r, j).* *= inv;
        };
        for (0..m + 2) |i| if (i != r) {
            e.at(i, s).* *= -inv;
        };
        e.at(r, s).* = inv;
        std.mem.swap(i64, &e.b[r], &e.v[s]);
        e.iterations += 1;
    }
    fn primal(e: *Engine, phase: usize) Status {
        const m = e.p.m;
        const n = e.p.n;
        const obj = if (phase == 1) m + 1 else m;
        while (e.iterations < e.o.max_iterations) {
            var s: ?usize = null;
            // Exact edge norm pricing, with periodic Bland fallback on degeneracy.
            const bland = e.o.pricing == .bland or e.iterations % 16 == 15;
            var best: f64 = 0;
            for (0..n + 1) |j| {
                if (e.v[j] == -1 or e.at(obj, j).* >= -e.o.tolerance) continue;
                var weight: f64 = 1;
                if (!bland) for (0..m) |i| {
                    weight += e.at(i, j).* * e.at(i, j).*;
                };
                const score = e.at(obj, j).* / @sqrt(weight);
                if (s == null or (bland and e.v[j] < e.v[s.?]) or (!bland and score < best)) {
                    s = j;
                    best = score;
                }
            }
            if (s == null) return .optimal;
            var relaxed = std.math.inf(f64);
            for (0..m) |i| if (e.at(i, s.?).* > e.o.tolerance) {
                relaxed = @min(relaxed, (e.at(i, n + 1).* + e.o.tolerance) / e.at(i, s.?).*);
            };
            var r: ?usize = null;
            var ratio = std.math.inf(f64);
            for (0..m) |i| {
                const a = e.at(i, s.?).*;
                if (a <= e.o.tolerance) continue;
                const q = e.at(i, n + 1).* / a;
                // Harris window, then stable pivot and Bland on equal ratios.
                if (q > relaxed) continue;
                if (r == null or q < ratio - e.o.tolerance or (@abs(q - ratio) <= e.o.tolerance and e.b[i] < e.b[r.?])) {
                    r = i;
                    ratio = q;
                }
            }
            if (r == null) {
                e.ray_col = s;
                return .unbounded;
            }
            e.pivot(r.?, s.?);
        }
        return .iteration_limit;
    }
    fn dual(e: *Engine) Status {
        const m = e.p.m;
        const n = e.p.n;
        while (e.iterations < e.o.max_iterations) {
            var r: ?usize = null;
            for (0..m) |i| if (e.at(i, n + 1).* < -e.o.tolerance and (r == null or e.b[i] < e.b[r.?])) {
                r = i;
            };
            if (r == null) return .optimal;
            var s: ?usize = null;
            var best = std.math.inf(f64);
            for (0..n + 1) |j| {
                if (e.v[j] == -1 or e.at(r.?, j).* >= -e.o.tolerance) continue;
                const ratio = e.at(m, j).* / (-e.at(r.?, j).*);
                if (s == null or ratio < best - e.o.tolerance or (@abs(ratio - best) <= e.o.tolerance and e.v[j] < e.v[s.?])) {
                    s = j;
                    best = ratio;
                }
            }
            if (s == null) {
                e.farkas_row = r;
                return .infeasible;
            }
            e.pivot(r.?, s.?);
        }
        return .iteration_limit;
    }
    fn slack(e: Engine, row: usize, original: usize) f64 {
        const id: @TypeOf(e.b[0]) = @intCast(e.p.n + original);
        for (e.b, 0..) |b, i| if (b == id) {
            return if (row == i) 1 else 0;
        };
        for (e.v, 0..) |v, j| if (v == id) {
            return e.at(row, j).*;
        };
        return 0;
    }
};
pub fn signature(p: cert.Problem) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update(std.mem.sliceAsBytes(p.a));
    h.update(std.mem.sliceAsBytes(p.c));
    return h.final();
}
pub fn solve(g: Allocator, p: cert.Problem, o: Options) !Solution {
    return solveWarm(g, p, o, null);
}
/// A snapshot is valid only for unchanged A,c and dimensions; bounds/RHS may change.
fn repairUpperBounds(p: cert.Problem, y: []f64) void {
    for (0..p.n) |j| {
        var aty = cert.Sum{};
        for (y, 0..) |v, i| aty.add(p.a[i * p.n + j], v);
        if (aty.nonNegative()) continue;
        var row: ?usize = null;
        var best: f64 = std.math.inf(f64);
        for (0..p.m) |i| {
            const a = p.a[i * p.n + j];
            if (a <= 0) continue;
            var singleton = true;
            for (0..p.n) |k| if (k != j and p.a[i * p.n + k] != 0) {
                singleton = false;
            };
            if (singleton and p.b[i] / a < best) {
                row = i;
                best = p.b[i] / a;
            }
        }
        if (row) |i| {
            const deficit = aty.value() orelse continue;
            const add = std.math.nextAfter(f64, @max(0, -deficit) / p.a[i * p.n + j], std.math.inf(f64));
            y[i] = std.math.nextAfter(f64, y[i] + add, std.math.inf(f64));
        }
    }
}
pub fn solveWarm(g: Allocator, p: cert.Problem, o: Options, warm: ?*const Basis) !Solution {
    var result = try solveWarmRaw(g, p, o, warm);
    errdefer result.deinit();
    // An unverified warm infeasibility claim is retried cold, never used to prune.
    if (warm != null and result.status == .infeasible and !cert.infeasible(p, result.farkas, o.tolerance)) {
        const fresh = try solveWarmRaw(g, p, o, null);
        result.deinit();
        result = fresh;
    }
    // Reconstruct candidate multipliers only against the UNCHANGED input. Bound
    // corrections and integer candidates must pass strict independent signs.
    if (result.status == .infeasible) {
        const candidate = try g.dupe(f64, result.farkas);
        defer g.free(candidate);
        repairUpperBounds(p, candidate);
        if (cert.infeasible(p, candidate, o.tolerance)) @memcpy(result.farkas, candidate);
        for (1..257) |scale| {
            for (candidate, result.farkas) |*v, y| v.* = @round(y * @as(f64, @floatFromInt(scale)));
            repairUpperBounds(p, candidate);
            if (cert.infeasible(p, candidate, o.tolerance)) {
                @memcpy(result.farkas, candidate);
                break;
            }
        }
    }
    var objective = cert.Sum{};
    for (result.x, p.c) |x, c| objective.add(x, c);
    result.objective = objective.value() orelse return error.NumericOverflow;
    if (result.status == .optimal or result.status == .unbounded) for (result.rc, p.c, 0..) |*v, c, j| {
        var sum = cert.Sum{};
        sum.add(c, 1);
        for (result.y, 0..) |y, i| sum.add(-y, p.a[i * p.n + j]);
        v.* = sum.value() orelse return error.NumericOverflow;
    };
    const verified = switch (result.status) {
        .optimal => cert.optimal(p, result.x, result.y, 100 * o.tolerance),
        .infeasible => cert.infeasible(p, result.farkas, o.tolerance),
        .unbounded => cert.unbounded(p, result.x, result.ray, o.tolerance),
        .iteration_limit => true,
    };
    if (!verified) return error.UncertifiedSolution;
    return result;
}
fn solveWarmRaw(g: Allocator, p: cert.Problem, o: Options, warm: ?*const Basis) !Solution {
    if (o.algorithm == .revised and (warm == null or warm.?.tableau.len == 0)) return @import("revised.zig").solve(g, p, o, warm);
    if (!p.valid() or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidProblem;
    const m = p.m;
    const n = p.n;
    const d = try g.alloc(f64, (m + 2) * (n + 2));
    defer g.free(d);
    const b = try g.alloc(i64, m);
    defer g.free(b);
    const v = try g.alloc(i64, n + 1);
    defer g.free(v);
    var e = Engine{ .g = g, .p = p, .o = o, .d = d, .b = b, .v = v };
    @memset(d, 0);
    for (0..m) |i| {
        for (0..n) |j| e.at(i, j).* = p.a[i * n + j];
        b[i] = @intCast(n + i);
        e.at(i, n).* = -1;
        e.at(i, n + 1).* = p.b[i];
    }
    for (0..n) |j| {
        v[j] = @intCast(j);
        e.at(m, j).* = p.c[j];
    }
    v[n] = -1;
    e.at(m + 1, n).* = 1;
    var status: Status = .optimal;
    var farkas_row: ?usize = null;
    var used_warm = false;
    if (warm) |w| if (w.n == n and w.m == m and w.tableau.len == d.len and w.basic.len == m and w.nonbasic.len == n + 1 and w.rhs.len == m and w.signature == signature(p)) {
        @memcpy(d, w.tableau);
        @memcpy(b, w.basic);
        @memcpy(v, w.nonbasic);
        const delta = try g.alloc(f64, m);
        defer g.free(delta);
        for (delta, 0..) |*r, i| r.* = p.b[i] - w.rhs[i];
        for (0..m + 2) |i| {
            var add: f64 = 0;
            for (delta, 0..) |r, k| add += e.slack(i, k) * r;
            e.at(i, n + 1).* += add;
        }
        var dual_feasible = true;
        for (0..n + 1) |j| if (v[j] != -1 and e.at(m, j).* < -o.tolerance) {
            dual_feasible = false;
        };
        if (dual_feasible) {
            status = e.dual();
            used_warm = true;
            if (status == .infeasible) farkas_row = e.farkas_row;
        }
    };
    if (!used_warm) {
        // Reinitialize after a rejected snapshot.
        @memset(d, 0);
        for (0..m) |i| {
            for (0..n) |j| e.at(i, j).* = p.a[i * n + j];
            b[i] = @intCast(n + i);
            e.at(i, n).* = -1;
            e.at(i, n + 1).* = p.b[i];
        }
        for (0..n) |j| {
            v[j] = @intCast(j);
            e.at(m, j).* = p.c[j];
        }
        v[n] = -1;
        e.at(m + 1, n).* = 1;
        var r: ?usize = null;
        for (0..m) |i| if (r == null or p.b[i] < p.b[r.?]) {
            r = i;
        };
        if (r != null and p.b[r.?] < -o.tolerance) {
            e.pivot(r.?, n);
            status = e.primal(1);
            if (status == .optimal and e.at(m + 1, n + 1).* < -o.tolerance) status = .infeasible;
            if (status == .optimal) {
                for (0..m) |i| if (b[i] == -1) {
                    var s: ?usize = null;
                    for (0..n + 1) |j| if (v[j] != -1 and @abs(e.at(i, j).*) > o.tolerance and (s == null or v[j] < v[s.?])) {
                        s = j;
                    };
                    if (s) |j| e.pivot(i, j);
                };
            }
        }
        if (status == .optimal) status = e.primal(2);
    }
    const x = try g.alloc(f64, n);
    errdefer g.free(x);
    @memset(x, 0);
    const y = try g.alloc(f64, m);
    errdefer g.free(y);
    @memset(y, 0);
    const rc = try g.dupe(f64, p.c);
    errdefer g.free(rc);
    const f = try g.alloc(f64, if (status == .infeasible) m else 0);
    errdefer g.free(f);
    const ray = try g.alloc(f64, if (status == .unbounded) n else 0);
    errdefer g.free(ray);
    @memset(ray, 0);
    for (b, 0..) |id, i| if (id >= 0 and id < n) {
        x[@intCast(id)] = e.at(i, n + 1).*;
    };
    var objective: f64 = 0;
    for (x, p.c) |a, c| objective += a * c;
    if (status == .optimal or status == .unbounded) {
        for (0..m) |i| y[i] = -e.slack(m, i);
        for (0..n) |j| for (y, 0..) |z, i| {
            rc[j] -= z * p.a[i * n + j];
        };
    }
    if (status == .infeasible) for (0..m) |i| {
        f[i] = e.slack(farkas_row orelse m + 1, i);
    };
    if (e.ray_col) |s| {
        if (v[s] >= 0 and v[s] < n) ray[@intCast(v[s])] = 1;
        for (b, 0..) |id, i| if (id >= 0 and id < n) {
            ray[@intCast(id)] = -e.at(i, s).*;
        };
    }
    var snapshot: ?Basis = null;
    if (status == .optimal) {
        const t = try g.dupe(f64, d);
        errdefer g.free(t);
        const bb = try g.dupe(i64, b);
        errdefer g.free(bb);
        const vv = try g.dupe(i64, v);
        errdefer g.free(vv);
        const rhs = try g.dupe(f64, p.b);
        snapshot = .{ .allocator = g, .n = n, .m = m, .tableau = t, .basic = bb, .nonbasic = vv, .rhs = rhs, .signature = signature(p), .row_sign = &.{} };
    }
    return .{ .allocator = g, .status = status, .objective = objective, .x = x, .y = y, .rc = rc, .farkas = f, .ray = ray, .iterations = e.iterations, .basis = snapshot };
}
