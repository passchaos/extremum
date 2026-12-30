//! Deterministic branch-and-bound with warm dual reoptimization, strong branching,
//! pseudocosts, rounding, diving, L1 feasibility pump, GMI, MIR, and cover cuts.
//! Parallelism evaluates sibling relaxations; queue decisions remain serial.
const std = @import("std");
const model = @import("model.zig");
const simplex = @import("simplex.zig");
const Allocator = std.mem.Allocator;
pub const Options = struct { max_nodes: usize = 100000, tolerance: f64 = 1e-7, threads: usize = 1, strong_candidates: usize = 3, reliability: usize = 2, diving: bool = false, cuts: bool = true, cut_rounds: usize = 2, pump_iterations: usize = 4 };
pub const Status = enum { optimal, infeasible, unbounded, node_limit };
pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    x: []f64,
    objective: f64,
    best_bound: f64,
    nodes: usize,
    cuts: usize,
    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.* = undefined;
    }
};
pub fn feasible(m: *const model.Model, x: []const f64, tol: f64, integer: bool) bool {
    if (x.len != m.variables.items.len) return false;
    for (x, m.variables.items) |v, b| {
        if (!std.math.isFinite(v) or v < b.lower - tol or v > b.upper + tol) return false;
        if (integer and b.kind != .continuous and @abs(v - @round(v)) > tol) return false;
    }
    for (m.constraints.items) |r| {
        var a: f64 = 0;
        for (r.terms) |t| a += t.coefficient * x[t.variable];
        if (a < r.lower - tol or a > r.upper + tol) return false;
    }
    return true;
}
fn objective(m: *const model.Model, x: []const f64) f64 {
    var v = m.objective_offset;
    for (x, m.variables.items) |a, b| v += a * b.cost;
    return v;
}
/// Pure cut formulas are exposed for independent validation and future tableau separation.
/// GMI for x_B=b-sum a_j x_j, x>=0, x_B integer. Returns normalized coefficients.
pub fn gmiCoefficient(a: f64, b: f64, integer: bool) f64 {
    const f = b - @floor(b);
    if (f < 1e-9 or f > 1 - 1e-9) return 0;
    if (integer) {
        const t = a - @floor(a);
        return if (t <= f) t / f else (1 - t) / (1 - f);
    }
    return if (a >= 0) a / f else -a / (1 - f);
}
/// MIR coefficient of integer column in sum a_j x_j >= b, x>=0.
pub fn mirCoefficient(a: f64, b: f64) f64 {
    const f = b - @floor(b);
    return @floor(a) + @max(0, (a - @floor(a) - f) / (1 - f));
}
fn coverCuts(m: *model.Model) !usize {
    const g = m.allocator;
    const initial = m.constraints.items.len;
    var count: usize = 0;
    var cover: std.ArrayList(model.Term) = .empty;
    defer cover.deinit(g);
    for (0..initial) |ri| {
        const r = m.constraints.items[ri];
        if (!std.math.isFinite(r.upper) or r.upper < 0) continue;
        cover.clearRetainingCapacity();
        var sum: f64 = 0;
        var valid = true;
        // Repeated terms would invalidate a binary cover; reject them.
        for (r.terms, 0..) |t, k| {
            if (t.coefficient <= 0 or m.variables.items[t.variable].kind != .binary) {
                valid = false;
                break;
            }
            for (r.terms[0..k]) |u| if (u.variable == t.variable) {
                valid = false;
            };
        }
        if (!valid) continue;
        for (r.terms) |t| {
            try cover.append(g, t);
            sum += t.coefficient;
            if (sum > r.upper + 1e-9) break;
        }
        if (sum <= r.upper + 1e-9) continue;
        var k = cover.items.len;
        while (k > 0) {
            k -= 1;
            if (sum - cover.items[k].coefficient > r.upper + 1e-9) {
                sum -= cover.items[k].coefficient;
                _ = cover.orderedRemove(k);
            }
        }
        for (cover.items) |*t| t.coefficient = 1;
        _ = try m.addConstraint(cover.items, -model.inf, @as(f64, @floatFromInt(cover.items.len - 1)));
        count += 1;
    }
    return count;
}
/// Separate dictionary GMI and source-row MIR cuts in original coordinates.
/// Free/split variables are deliberately excluded: no unsafe split-to-original
/// projection is attempted. Nonbasic slacks are treated as continuous.
fn mixedCuts(m: *model.Model, lp: *const model.LpSolution, limit: usize) !usize {
    if (lp.status != .optimal or lp.proof.basis == null or lp.proof.basis.?.tableau.len == 0) return 0;
    const canonical = lp.canonical;
    const n = canonical.n;
    if (n != m.variables.items.len) return 0;
    for (m.variables.items) |v| if (!std.math.isFinite(v.lower) or (v.kind != .continuous and @abs(v.lower - @round(v.lower)) > 1e-8)) return 0;
    const g = m.allocator;
    const coefficients = try g.alloc(f64, n);
    defer g.free(coefficients);
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    var cuts: usize = 0;
    const basis = lp.proof.basis.?;
    const width = n + 2;
    for (basis.basic, 0..) |id, row| {
        if (cuts >= limit) break;
        if (id < 0 or id >= n or m.variables.items[@intCast(id)].kind == .continuous) continue;
        const b = basis.tableau[row * width + n + 1];
        const fraction = b - @floor(b);
        if (fraction < 1e-6 or fraction > 1 - 1e-6) continue;
        @memset(coefficients, 0);
        var rhs: f64 = 1;
        for (basis.nonbasic, 0..) |nonbasic, col| {
            if (nonbasic < 0) continue;
            const a = basis.tableau[row * width + col];
            const integer = nonbasic < n and m.variables.items[@intCast(nonbasic)].kind != .continuous;
            const coefficient = gmiCoefficient(a, b, integer);
            if (nonbasic < n) coefficients[@intCast(nonbasic)] += coefficient else {
                const r: @TypeOf(n) = @intCast(nonbasic - @as(i64, @intCast(n)));
                rhs -= coefficient * canonical.b[r];
                for (0..n) |j| coefficients[j] -= coefficient * canonical.a[r * n + j];
            }
        }
        var lhs: f64 = 0;
        for (coefficients, lp.proof.x) |a, x| lhs += a * x;
        if (lhs >= rhs - 1e-6) continue;
        terms.clearRetainingCapacity();
        for (coefficients, m.variables.items, 0..) |a, v, j| {
            rhs += a * v.lower;
            if (@abs(a) > 1e-12) try terms.append(g, .{ .variable = j, .coefficient = a });
        }
        _ = try m.addConstraint(terms.items, rhs - 1e-8, model.inf);
        cuts += 1;
    }
    for (canonical.b, 0..) |b, row| {
        if (cuts >= limit) break;
        const fraction = b - @floor(b);
        if (fraction < 1e-6 or fraction > 1 - 1e-6) continue;
        var lhs: f64 = 0;
        var rhs = @floor(b);
        for (m.variables.items, 0..) |v, j| {
            const a = canonical.a[row * n + j];
            coefficients[j] = if (v.kind != .continuous) mirCoefficient(a, b) else if (a < 0) a / (1 - fraction) else 0;
            lhs += coefficients[j] * lp.proof.x[j];
        }
        if (lhs <= rhs + 1e-6) continue;
        terms.clearRetainingCapacity();
        for (coefficients, m.variables.items, 0..) |a, v, j| {
            rhs += a * v.lower;
            if (@abs(a) > 1e-12) try terms.append(g, .{ .variable = j, .coefficient = a });
        }
        _ = try m.addConstraint(terms.items, -model.inf, rhs + 1e-8);
        cuts += 1;
    }
    return cuts;
}
const Node = struct {
    m: model.Model,
    lp: model.LpSolution,
    depth: usize,
    serial: usize,
    fn deinit(n: *Node) void {
        n.lp.deinit();
        n.m.deinit();
    }
};
const Job = struct {
    m: *const model.Model,
    basis: ?*const simplex.Basis,
    result: ?model.LpSolution = null,
    err: ?anyerror = null,
    fn run(j: *Job) void {
        j.result = j.m.solveLpWarm(.{}, j.basis) catch |err| {
            j.err = err;
            return;
        };
    }
};
fn children(parent: *Node, var_id: usize, o: Options, serial: usize) ![2]Node {
    const g = parent.m.allocator;
    var left = try parent.m.clone(g);
    errdefer left.deinit();
    var right = try parent.m.clone(g);
    errdefer right.deinit();
    const value = parent.lp.x[var_id];
    left.variables.items[var_id].upper = @min(left.variables.items[var_id].upper, @floor(value));
    right.variables.items[var_id].lower = @max(right.variables.items[var_id].lower, @ceil(value));
    const basis = if (parent.lp.proof.basis) |*b| b else null;
    var jobs = [_]Job{ .{ .m = &left, .basis = basis }, .{ .m = &right, .basis = basis } };
    if (o.threads > 1) {
        const thread = try std.Thread.spawn(.{}, Job.run, .{&jobs[0]});
        Job.run(&jobs[1]);
        thread.join();
    } else {
        Job.run(&jobs[0]);
        Job.run(&jobs[1]);
    }
    errdefer for (&jobs) |*j| if (j.result) |*r| {
        r.deinit();
    };
    for (jobs) |j| if (j.err) |err| return err;
    return .{ .{ .m = left, .lp = jobs[0].result.?, .depth = parent.depth + 1, .serial = serial }, .{ .m = right, .lp = jobs[1].result.?, .depth = parent.depth + 1, .serial = serial + 1 } };
}
pub fn solve(original: *const model.Model, o: Options) !Solution {
    if (o.threads == 0 or o.max_nodes == 0 or !std.math.isFinite(o.tolerance) or o.tolerance <= 0) return error.InvalidOptions;
    if (original.quadratic.items.len != 0 or original.cones.items.len != 0) return error.NotLinear;
    const g = original.allocator;
    var queue: std.ArrayList(Node) = .empty;
    defer {
        for (queue.items) |*n| n.deinit();
        queue.deinit(g);
    }
    var cuts: usize = 0;
    var bound: f64 = model.inf;
    {
        var root = try original.clone(g);
        errdefer root.deinit();
        for (root.variables.items) |*v| if (v.kind != .continuous) {
            v.lower = @ceil(v.lower);
            v.upper = @floor(v.upper);
        };
        cuts = if (o.cuts) try coverCuts(&root) else 0;
        var relax = try root.solveLp(.{ .algorithm = if (o.cuts) .dictionary else .revised });
        errdefer relax.deinit();
        if (o.cuts) for (0..o.cut_rounds) |_| {
            const added = try mixedCuts(&root, &relax, 8);
            if (added == 0) break;
            cuts += added;
            const fresh = try root.solveLp(.{ .algorithm = .dictionary });
            relax.deinit();
            relax = fresh;
        };
        bound = relax.objective;
        try queue.append(g, .{ .m = root, .lp = relax, .depth = 0, .serial = 0 });
    }
    const x = try g.alloc(f64, original.variables.items.len);
    errdefer g.free(x);
    @memset(x, 0);
    var incumbent = model.inf;
    var nodes: usize = 1;
    var serial: usize = 1;
    const costs = try g.alloc(f64, x.len);
    defer g.free(costs);
    @memset(costs, 1);
    const observations = try g.alloc(usize, x.len);
    defer g.free(observations);
    @memset(observations, 0);
    return search(original, o, g, &queue, x, &incumbent, &bound, &nodes, &serial, costs, observations, cuts);
}
fn record(original: *const model.Model, candidate: []const f64, tol: f64, x: []f64, incumbent: *f64) bool {
    if (!feasible(original, candidate, tol, true)) return false;
    const obj = objective(original, candidate);
    if (obj < incumbent.*) {
        incumbent.* = obj;
        @memcpy(x, candidate);
    }
    return true;
}
/// L1 feasibility pump with integer fixing/continuous repair and deterministic
/// cycle diversification. It never changes the branch-and-bound proof bound.
fn pump(node: *const Node, original: *const model.Model, o: Options, x: []f64, incumbent: *f64) !void {
    const g = node.m.allocator;
    const n = original.variables.items.len;
    const target = try g.dupe(f64, node.lp.x);
    defer g.free(target);
    for (target, original.variables.items) |*v, b| if (b.kind != .continuous) {
        v.* = @round(v.*);
    };
    for (0..o.pump_iterations) |iteration| {
        {
            var fixed = try node.m.clone(g);
            defer fixed.deinit();
            for (fixed.variables.items, target) |*v, t| if (v.kind != .continuous) {
                v.lower = t;
                v.upper = t;
            };
            var repaired = try fixed.solveLp(.{});
            defer repaired.deinit();
            if (repaired.status == .optimal and record(original, repaired.x, o.tolerance, x, incumbent)) return;
        }
        var distance = try node.m.clone(g);
        defer distance.deinit();
        distance.objective_offset = 0;
        for (distance.variables.items) |*v| v.cost = 0;
        for (original.variables.items, 0..) |v, j| if (v.kind != .continuous) {
            const d = try distance.addVar(0, model.inf, 1);
            _ = try distance.addConstraint(&.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = d, .coefficient = -1 } }, -model.inf, target[j]);
            _ = try distance.addConstraint(&.{ .{ .variable = j, .coefficient = -1 }, .{ .variable = d, .coefficient = -1 } }, -model.inf, -target[j]);
        };
        var relaxed = try distance.solveLp(.{});
        defer relaxed.deinit();
        if (relaxed.status != .optimal) return;
        if (record(original, relaxed.x[0..n], o.tolerance, x, incumbent)) return;
        var repeated = true;
        var fractional: ?usize = null;
        var best: f64 = 0;
        for (target, original.variables.items, 0..) |*t, v, j| if (v.kind != .continuous) {
            const value = relaxed.x[j];
            const rounded = @round(value);
            if (rounded != t.*) repeated = false;
            t.* = rounded;
            const fraction = @abs(value - rounded);
            if (fraction > best) {
                best = fraction;
                fractional = j;
            }
        };
        if (repeated and fractional != null) {
            const j = fractional.?;
            target[j] = if (iteration % 2 == 0) @floor(relaxed.x[j]) else @ceil(relaxed.x[j]);
            if (target[j] == @round(relaxed.x[j])) target[j] = if (target[j] < relaxed.x[j]) @ceil(relaxed.x[j]) else @floor(relaxed.x[j]);
        }
    }
}
fn dive(node: *const Node, original: *const model.Model, o: Options, x: []f64, incumbent: *f64) !void {
    var m = try node.m.clone(node.m.allocator);
    defer m.deinit();
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    for (0..16) |_| {
        if (lp.status != .optimal) return;
        if (record(original, lp.x, o.tolerance, x, incumbent)) return;
        var chosen: ?usize = null;
        var score: f64 = model.inf;
        for (lp.x, m.variables.items, 0..) |v, b, j| if (b.kind != .continuous) {
            const f = @abs(v - @round(v));
            if (f > o.tolerance and f < score) {
                chosen = j;
                score = f;
            }
        };
        if (chosen == null) return;
        const j = chosen.?;
        const target = @round(lp.x[j]);
        const v = &m.variables.items[j];
        if (target < lp.x[j]) v.upper = target else v.lower = target;
        const warm = if (lp.proof.basis) |*b| b else null;
        const next = try m.solveLpWarm(.{}, warm);
        lp.deinit();
        lp = next;
    }
}
fn search(original: *const model.Model, o: Options, g: Allocator, queue: *std.ArrayList(Node), x: []f64, incumbent: *f64, bound: *f64, nodes: *usize, serial: *usize, costs: []f64, observations: []usize, cuts: usize) !Solution {
    // Queue/x ownership remains with caller on failure.
    var status: Status = .optimal;
    while (queue.items.len > 0) {
        if (nodes.* >= o.max_nodes and nodes.* > 1) {
            status = .node_limit;
            break;
        }
        var best: usize = 0;
        for (queue.items, 0..) |n, i| {
            const old = queue.items[best];
            if ((o.diving and n.depth > old.depth) or (!o.diving and (n.lp.objective < old.lp.objective or (n.lp.objective == old.lp.objective and n.serial < old.serial)))) best = i;
        }
        var node = queue.orderedRemove(best);
        defer node.deinit();
        if (node.lp.status == .infeasible) continue;
        if (node.lp.status == .unbounded) {
            if (!feasible(original, node.lp.x, o.tolerance, true)) return error.UnboundedIntegerRelaxationUnsupported;
            const ray = try node.lp.canonical.reconstruct(g, node.lp.proof.ray, true);
            defer g.free(ray);
            for (ray, original.variables.items) |r, v| if (v.kind != .continuous and @abs(r - @round(r)) > o.tolerance) return error.UnboundedIntegerRelaxationUnsupported;
            @memcpy(x, node.lp.x);
            incumbent.* = -model.inf;
            bound.* = -model.inf;
            status = .unbounded;
            break;
        }
        if (node.lp.status != .optimal) return error.RelaxationLimit;
        bound.* = node.lp.objective;
        if (node.lp.objective >= incumbent.* - o.tolerance) continue;
        const rounded = try g.dupe(f64, node.lp.x);
        defer g.free(rounded);
        for (rounded, original.variables.items) |*v, b| if (b.kind != .continuous) {
            v.* = @round(v.*);
        };
        if (feasible(original, rounded, o.tolerance, true)) {
            const obj = objective(original, rounded);
            if (obj < incumbent.*) {
                incumbent.* = obj;
                @memcpy(x, rounded);
            }
        }
        if (node.depth == 0 and incumbent.* == model.inf) {
            try pump(&node, original, o, x, incumbent);
            try dive(&node, original, o, x, incumbent);
        }
        var chosen: ?usize = null;
        var score: f64 = -1;
        for (node.lp.x, node.m.variables.items, 0..) |v, b, j| {
            const f = v - @floor(v);
            if (b.kind == .continuous or @min(f, 1 - f) <= o.tolerance) continue;
            const s = @min(f, 1 - f) * costs[j];
            if (s > score) {
                score = s;
                chosen = j;
            }
        }
        if (chosen == null) {
            // Incumbents contain exact rounded integers, never tolerance-fractional
            // LP values (whose cost can spuriously beat the integer optimum).
            if (!record(original, rounded, o.tolerance, x, incumbent)) {
                var fixed = try node.m.clone(g);
                defer fixed.deinit();
                for (fixed.variables.items, rounded) |*v, t| if (v.kind != .continuous) {
                    v.lower = t;
                    v.upper = t;
                };
                var repaired = try fixed.solveLp(.{});
                defer repaired.deinit();
                if (repaired.status != .optimal or !record(original, repaired.x, o.tolerance, x, incumbent)) return error.IntegralRelaxationNumericalFailure;
            }
            continue;
        }
        // Reliability branching: bounded candidate probes, reuse chosen children.
        var pair = try children(&node, chosen.?, o, serial.*);
        var owned = true;
        defer if (owned) {
            for (&pair) |*n| n.deinit();
        };
        nodes.* += 2;
        serial.* += 2;
        const parent_obj = node.lp.objective;
        var bestscore: f64 = -1;
        var candidates: usize = 0;
        for (node.lp.x, node.m.variables.items, 0..) |v, b, j| {
            const f = v - @floor(v);
            if (b.kind == .continuous or @min(f, 1 - f) <= o.tolerance or observations[j] >= o.reliability or candidates >= o.strong_candidates or nodes.* >= o.max_nodes) continue;
            candidates += 1;
            var trial: [2]Node = undefined;
            const same = j == chosen.?;
            if (!same) {
                trial = try children(&node, j, o, serial.*);
                nodes.* += 2;
                serial.* += 2;
            }
            const tested = if (same) &pair else &trial;
            var gain: f64 = 1e30;
            for (tested) |n| gain = @min(gain, if (n.lp.status == .infeasible) @as(f64, 1e20) else @max(0, n.lp.objective - parent_obj));
            observations[j] += 1;
            costs[j] = (costs[j] * @as(f64, @floatFromInt(observations[j] - 1)) + gain / @min(f, 1 - f)) / @as(f64, @floatFromInt(observations[j]));
            if (gain > bestscore) {
                bestscore = gain;
                if (!same) {
                    for (&pair) |*n| n.deinit();
                    pair = trial;
                    chosen = j;
                }
            } else if (!same) for (&trial) |*n| n.deinit();
        }
        try queue.ensureUnusedCapacity(g, 2);
        for (pair) |n| queue.appendAssumeCapacity(n);
        owned = false;
    }
    if (status == .optimal and incumbent.* == model.inf) status = .infeasible;
    if (status == .optimal) bound.* = incumbent.*;
    if (status == .node_limit) {
        bound.* = model.inf;
        for (queue.items) |n| if (n.lp.status == .optimal) {
            bound.* = @min(bound.*, n.lp.objective);
        };
    }
    return .{ .allocator = g, .status = status, .x = x, .objective = incumbent.*, .best_bound = bound.*, .nodes = nodes.*, .cuts = cuts };
}
/// General cyclic e-graph extraction: active eclasses, exactly one selected enode,
/// child closure, and big-M topological levels prohibit every selected cycle.
pub const DagExtractionMilp = struct {
    pub const Enode = struct { eclass: usize, children: []const usize, cost: f64 };
    pub fn encode(g: Allocator, classes: usize, nodes: []const Enode, root: usize) !model.Model {
        if (root >= classes) return error.InvalidGraph;
        var m = model.Model.init(g);
        errdefer m.deinit();
        for (nodes) |n| {
            if (n.eclass >= classes or n.cost < 0 or !std.math.isFinite(n.cost)) return error.InvalidGraph;
            _ = try m.addBinary(n.cost);
        }
        const active = m.variables.items.len;
        for (0..classes) |_| {
            _ = try m.addBinary(0);
        }
        const levels = m.variables.items.len;
        for (0..classes) |_| {
            _ = try m.addVar(0, @floatFromInt(classes), 0);
        }
        m.variables.items[active + root].lower = 1;
        var terms: std.ArrayList(model.Term) = .empty;
        defer terms.deinit(g);
        for (0..classes) |c| {
            terms.clearRetainingCapacity();
            try terms.append(g, .{ .variable = active + c, .coefficient = -1 });
            for (nodes, 0..) |n, j| if (n.eclass == c) {
                try terms.append(g, .{ .variable = j, .coefficient = 1 });
            };
            _ = try m.addConstraint(terms.items, 0, 0);
        }
        const big: @TypeOf(@as(f64, 0)) = @floatFromInt(classes + 1);
        for (nodes, 0..) |n, j| for (n.children) |child| {
            if (child >= classes) return error.InvalidGraph;
            _ = try m.addConstraint(&.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = active + child, .coefficient = -1 } }, -model.inf, 0);
            _ = try m.addConstraint(&.{ .{ .variable = levels + n.eclass, .coefficient = 1 }, .{ .variable = levels + child, .coefficient = -1 }, .{ .variable = j, .coefficient = -big } }, 1 - big, model.inf);
        };
        return m;
    }
    pub fn solve(g: Allocator, classes: usize, nodes: []const Enode, root: usize, o: Options) !Solution {
        var m = try encode(g, classes, nodes, root);
        defer m.deinit();
        return m.solveMilp(o);
    }
};
