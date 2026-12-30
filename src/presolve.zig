//! Conservative, reversible presolve. FBBT and fixed substitutions retain the
//! original row provenance, so primal and row-dual reconstruction is algebraic.
const std = @import("std");
const model = @import("model.zig");
pub const Status = enum { reduced, infeasible, unbounded };
pub const Result = struct {
    allocator: std.mem.Allocator,
    reduced: model.Model,
    status: Status,
    map: []?usize,
    fixed: []f64,
    rows: []usize,
    pub fn deinit(r: *Result) void {
        r.reduced.deinit();
        r.allocator.free(r.map);
        r.allocator.free(r.fixed);
        r.allocator.free(r.rows);
        r.* = undefined;
    }
    pub fn primal(r: Result, g: std.mem.Allocator, x: []const f64) ![]f64 {
        if (x.len != r.reduced.variables.items.len) return error.DimensionMismatch;
        const out = try g.dupe(f64, r.fixed);
        for (r.map, 0..) |v, j| if (v) |i| {
            out[j] = x[i];
        };
        return out;
    }
    pub fn dual(r: Result, g: std.mem.Allocator, y: []const f64, original_rows: usize) ![]f64 {
        if (y.len != r.rows.len) return error.DimensionMismatch;
        const out = try g.alloc(f64, original_rows);
        @memset(out, 0);
        for (y, r.rows) |v, i| out[i] = v;
        return out;
    }
};
pub fn run(original: *const model.Model, tol: f64) !Result {
    if (!std.math.isFinite(tol) or tol < 0) return error.InvalidTolerance;
    const g = original.allocator;
    var work = try original.clone(g);
    defer work.deinit();
    var status: Status = .reduced;
    // Interval propagation, including singleton rows and integer rounding.
    for (0..32) |_| {
        var changed = false;
        for (work.variables.items) |v| if (v.lower > v.upper + tol) {
            status = .infeasible;
        };
        if (status == .infeasible) break;
        for (work.constraints.items) |r| {
            var minimum: f64 = 0;
            var maximum: f64 = 0;
            for (r.terms) |t| {
                if (t.coefficient == 0) continue;
                const v = work.variables.items[t.variable];
                minimum += t.coefficient * (if (t.coefficient > 0) v.lower else v.upper);
                maximum += t.coefficient * (if (t.coefficient > 0) v.upper else v.lower);
            }
            if (minimum > r.upper + tol or maximum < r.lower - tol) {
                status = .infeasible;
                break;
            }
            for (r.terms, 0..) |t, skip| {
                if (t.coefficient == 0) continue;
                var lo: f64 = 0;
                var hi: f64 = 0;
                for (r.terms, 0..) |s, k| {
                    if (k == skip or s.coefficient == 0) continue;
                    const v = work.variables.items[s.variable];
                    lo += s.coefficient * (if (s.coefficient > 0) v.lower else v.upper);
                    hi += s.coefficient * (if (s.coefficient > 0) v.upper else v.lower);
                }
                var lower = (r.lower - hi) / t.coefficient;
                var upper = (r.upper - lo) / t.coefficient;
                if (t.coefficient < 0) std.mem.swap(f64, &lower, &upper);
                const v = &work.variables.items[t.variable];
                if (v.kind != .continuous) {
                    lower = @ceil(lower - tol);
                    upper = @floor(upper + tol);
                }
                if (!std.math.isNan(lower) and lower > v.lower + tol) {
                    v.lower = lower;
                    changed = true;
                }
                if (!std.math.isNan(upper) and upper < v.upper - tol) {
                    v.upper = upper;
                    changed = true;
                }
            }
        }
        if (!changed or status == .infeasible) break;
    }
    var reduced = model.Model.init(g);
    errdefer reduced.deinit();
    reduced.objective_offset = work.objective_offset;
    reduced.objective_sense = work.objective_sense;
    const map = try g.alloc(?usize, work.variables.items.len);
    errdefer g.free(map);
    const fixed = try g.alloc(f64, work.variables.items.len);
    errdefer g.free(fixed);
    @memset(fixed, 0);
    for (work.variables.items, 0..) |v, j| {
        if (v.lower == v.upper and std.math.isFinite(v.lower)) {
            map[j] = null;
            fixed[j] = v.lower;
            reduced.objective_offset += v.cost * v.lower;
        } else {
            map[j] = try reduced.addVar(v.lower, v.upper, v.cost);
            reduced.variables.items[map[j].?].kind = v.kind;
        }
    }
    var row_map: std.ArrayList(usize) = .empty;
    defer row_map.deinit(g);
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    for (work.constraints.items, 0..) |r, i| {
        terms.clearRetainingCapacity();
        var offset: f64 = 0;
        for (r.terms) |t| {
            if (map[t.variable]) |j| {
                try terms.append(g, .{ .variable = j, .coefficient = t.coefficient });
            } else offset += t.coefficient * fixed[t.variable];
        }
        if (terms.items.len == 0 and r.lower <= offset + tol and r.upper >= offset - tol) continue;
        _ = try reduced.addConstraint(terms.items, r.lower - offset, r.upper - offset);
        try row_map.append(g, i);
    }
    // Isolated improving columns provide an immediate (non-proof) diagnostic.
    for (reduced.variables.items, 0..) |v, j| {
        var used = false;
        for (reduced.constraints.items) |r| for (r.terms) |t| if (t.variable == j and t.coefficient != 0) {
            used = true;
        };
        if (!used and ((v.cost < 0 and v.upper == model.inf) or (v.cost > 0 and v.lower == -model.inf)) and status != .infeasible) status = .unbounded;
    }
    // Quadratic/conic models must not use LP fixed-substitution presolve.
    if (original.quadratic.items.len != 0 or original.cones.items.len != 0) return error.NotLinear;
    const rows = try row_map.toOwnedSlice(g);
    return .{ .allocator = g, .reduced = reduced, .status = status, .map = map, .fixed = fixed, .rows = rows };
}
