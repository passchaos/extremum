//! Certified Exact-Rational LP/MILP Structural Presolve & Postsolve (`extremum.exact_presolve`, v0.2.4).
//!
//! Operates strictly in checked `i128` rational arithmetic (`rational_basis.Rational`) with
//! ZERO silent floating-point rounding: every emitted coefficient, cost, bound, and offset in
//! the reduced `model.Model` is verified bit-exact via `Rational.toF64Exact()`. Any `i128`
//! overflow or non-dyadic intermediate value fails closed (skips that reduction atomically
//! without corrupting the model).
//!
//! Exact reduction rules (with full reverse-order primal + dual + basis + Farkas + ray postsolve):
//! 1. Direct variable/row contradictions (`lo > hi`) -> exact `.infeasible` + Farkas proof (LP).
//! 2. Empty row removal & contradiction detection.
//! 3. Fixed variable substitution (`lo == hi`).
//! 4. Singleton row bound tightening & elimination (integer `ceil`/`floor` on MILP variables).
//! 5. Redundant row removal & forcing row elimination (`min_act == U` or `max_act == L`, plus
//!    1-row Farkas proofs on `min_act > U` / `max_act < L`).
//! 6. Parallel / duplicate row detection & bound tightening (`a_{i2} = lambda * a_{i1}`, with
//!    exact 2-row Farkas proofs on contradiction).
//! 7. Dual-implied column fixing (monotone-sign columns whose reduced cost sign is forced for
//!    all dual-feasible multipliers; preserves both optimal duals and Farkas proofs).
//! 8. Dominated / parallel column fixing (`a_{.j} = lambda * a_{.k}` with unbounded dominator).
//! 9. Implied-free singleton column elimination (equality rows and active-cost one-sided rows).
//! 10. Doubleton equality substitution (`a_1 x_1 + a_2 x_2 = b`, with MILP integrality guard,
//!     fill-in cap, and exact primal/dual/basis/Farkas/ray postsolve).
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

pub const Clock = struct {
    context: *anyopaque,
    now: *const fn (*anyopaque) i128,
};

pub const Options = struct {
    max_rounds: usize = 16,
    max_doubleton_col_degree: usize = 16,
    enable_singleton_rows: bool = true,
    enable_doubleton_eq: bool = true,
    enable_forcing_and_redundant_rows: bool = true,
    enable_parallel_rows: bool = true,
    enable_dual_column_fixing: bool = true,
    enable_dominated_columns: bool = true,
    enable_implied_free: bool = true,
    /// When true (used by LP solvers), ignores integer/binary variable kinds and preserves
    /// the exact continuous LP relaxation without integer rounding.
    relax_integrality: bool = false,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Status = enum {
    unchanged,
    reduced,
    infeasible,
};

pub const Stats = struct {
    attempted: usize = 0,
    rounds: usize = 0,
    eliminated_vars: usize = 0,
    eliminated_rows: usize = 0,
    fixed_vars: usize = 0,
    empty_rows: usize = 0,
    singleton_rows: usize = 0,
    doubleton_substitutions: usize = 0,
    forcing_rows: usize = 0,
    redundant_rows: usize = 0,
    parallel_rows: usize = 0,
    dual_fixed_cols: usize = 0,
    dominated_cols: usize = 0,
    implied_free_cols: usize = 0,
    infeasible_detected: usize = 0,
    overflow_skips: usize = 0,
    inexact_skips: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    postsolve_fallbacks: usize = 0,
    presolve_ns: u64 = 0,
};

pub fn mergeStats(dst: *Stats, add: Stats) void {
    dst.attempted += add.attempted;
    dst.rounds += add.rounds;
    dst.eliminated_vars += add.eliminated_vars;
    dst.eliminated_rows += add.eliminated_rows;
    dst.fixed_vars += add.fixed_vars;
    dst.empty_rows += add.empty_rows;
    dst.singleton_rows += add.singleton_rows;
    dst.doubleton_substitutions += add.doubleton_substitutions;
    dst.forcing_rows += add.forcing_rows;
    dst.redundant_rows += add.redundant_rows;
    dst.parallel_rows += add.parallel_rows;
    dst.dual_fixed_cols += add.dual_fixed_cols;
    dst.dominated_cols += add.dominated_cols;
    dst.implied_free_cols += add.implied_free_cols;
    dst.infeasible_detected += add.infeasible_detected;
    dst.overflow_skips += add.overflow_skips;
    dst.inexact_skips += add.inexact_skips;
    dst.stopped_budget += add.stopped_budget;
    dst.rejected_source += add.rejected_source;
    dst.postsolve_fallbacks += add.postsolve_fallbacks;
    dst.presolve_ns +|= add.presolve_ns;
}

pub const VarStatus = enum(u8) {
    basic,
    at_lower,
    at_upper,
    fixed,
    free_zero,
};

pub const Bound = union(enum) {
    neg_inf,
    pos_inf,
    finite: R,

    pub fn isFinite(b: Bound) bool {
        return b == .finite;
    }

    pub fn fromLowerF64(v: f64) !Bound {
        if (std.math.isNan(v) or v == model.inf) return error.InvalidBounds;
        if (v == -model.inf) return .neg_inf;
        return .{ .finite = try R.fromF64(v) };
    }

    pub fn fromUpperF64(v: f64) !Bound {
        if (std.math.isNan(v) or v == -model.inf) return error.InvalidBounds;
        if (v == model.inf) return .pos_inf;
        return .{ .finite = try R.fromF64(v) };
    }

    pub fn toF64Exact(b: Bound) !f64 {
        return switch (b) {
            .neg_inf => -model.inf,
            .pos_inf => model.inf,
            .finite => |q| try q.toF64Exact(),
        };
    }

    pub fn toF64Approx(b: Bound) f64 {
        return switch (b) {
            .neg_inf => -model.inf,
            .pos_inf => model.inf,
            .finite => |q| rToF64(q),
        };
    }
};

fn rToF64(q: R) f64 {
    if (q.num == 0) return 0.0;
    if (q.bounds()) |b| {
        if (b.lower == b.upper) return b.lower;
        return 0.5 * (b.lower + b.upper);
    } else |_| {
        return @as(f64, @floatFromInt(q.num)) / @as(f64, @floatFromInt(q.den));
    }
}

fn rCmp(a: R, b: R) !std.math.Order {
    if (!a.valid() or !b.valid()) return error.InvalidRational;
    if (a.num == b.num and a.den == b.den) return .eq;
    if (a.num < 0 and b.num >= 0) return .lt;
    if (a.num > 0 and b.num <= 0) return .gt;
    if (a.num == 0) return if (b.num > 0) .lt else .gt;
    const g: i128 = @intCast(std.math.gcd(@as(u128, @intCast(a.den)), @as(u128, @intCast(b.den))));
    const lhs = @mulWithOverflow(a.num, @divExact(b.den, g));
    if (lhs[1] != 0) return error.Overflow;
    const rhs = @mulWithOverflow(b.num, @divExact(a.den, g));
    if (rhs[1] != 0) return error.Overflow;
    return std.math.order(lhs[0], rhs[0]);
}

fn rFloor(q: R) !R {
    if (!q.valid()) return error.InvalidRational;
    if (q.den == 1) return q;
    const quot = @divFloor(q.num, q.den);
    if (quot == std.math.minInt(i128)) return error.Overflow;
    return .{ .num = quot, .den = 1 };
}

fn rCeil(q: R) !R {
    if (!q.valid()) return error.InvalidRational;
    if (q.den == 1) return q;
    const rem = @mod(q.num, q.den);
    const fl = @divFloor(q.num, q.den);
    if (rem == 0) return .{ .num = fl, .den = 1 };
    const res = @addWithOverflow(fl, @as(i128, 1));
    if (res[1] != 0) return error.Overflow;
    return .{ .num = res[0], .den = 1 };
}

fn boundCmp(a: Bound, b: Bound) !std.math.Order {
    return switch (a) {
        .neg_inf => switch (b) {
            .neg_inf => .eq,
            .finite, .pos_inf => .lt,
        },
        .pos_inf => switch (b) {
            .pos_inf => .eq,
            .neg_inf, .finite => .gt,
        },
        .finite => |qa| switch (b) {
            .neg_inf => .gt,
            .pos_inf => .lt,
            .finite => |qb| rCmp(qa, qb),
        },
    };
}

fn boundMax(a: Bound, b: Bound) !Bound {
    return if ((try boundCmp(a, b)) == .lt) b else a;
}

fn boundMin(a: Bound, b: Bound) !Bound {
    return if ((try boundCmp(a, b)) == .gt) b else a;
}

fn boundSubR(b: Bound, delta: R) !Bound {
    return switch (b) {
        .neg_inf => .neg_inf,
        .pos_inf => .pos_inf,
        .finite => |q| .{ .finite = try q.sub(delta) },
    };
}

fn boundDivR(b: Bound, d: R) !Bound {
    if (d.num == 0) return error.DivisionByZero;
    return switch (b) {
        .neg_inf => if (d.num > 0) .neg_inf else .pos_inf,
        .pos_inf => if (d.num > 0) .pos_inf else .neg_inf,
        .finite => |q| .{ .finite = try q.div(d) },
    };
}

fn boundMulR(b: Bound, c: R) !Bound {
    if (c.num == 0) return .{ .finite = R.zero };
    return switch (b) {
        .neg_inf => if (c.num > 0) .neg_inf else .pos_inf,
        .pos_inf => if (c.num > 0) .pos_inf else .neg_inf,
        .finite => |q| .{ .finite = try q.mul(c) },
    };
}

fn boundAdd(a: Bound, b: Bound) !Bound {
    return switch (a) {
        .neg_inf => switch (b) {
            .pos_inf => error.Indeterminate,
            else => .neg_inf,
        },
        .pos_inf => switch (b) {
            .neg_inf => error.Indeterminate,
            else => .pos_inf,
        },
        .finite => |qa| switch (b) {
            .neg_inf => .neg_inf,
            .pos_inf => .pos_inf,
            .finite => |qb| .{ .finite = try qa.add(qb) },
        },
    };
}

fn tightenIntBound(b: Bound, kind: model.Kind, is_lower: bool) !Bound {
    if (kind == .continuous) return b;
    var out = switch (b) {
        .finite => |q| Bound{ .finite = if (is_lower) try rCeil(q) else try rFloor(q) },
        else => b,
    };
    if (kind == .binary) {
        if (is_lower) {
            out = try boundMax(out, .{ .finite = R.zero });
        } else {
            out = try boundMin(out, .{ .finite = R.one });
        }
    }
    return out;
}

const RowTerm = struct {
    col: usize,
    coeff: R,
};

const ColEntry = struct {
    row: usize,
    coeff: R,
};

const ForcedVarInfo = struct {
    col: usize,
    coeff: R,
    val: R,
    at_lower: bool,
    was_fixed: bool,
    old_lo: Bound,
    old_hi: Bound,
    cost: R,
    col_entries: []ColEntry,
};

const Step = union(enum) {
    empty_row: struct {
        row: usize,
    },
    redundant_row: struct {
        row: usize,
    },
    fixed_var: struct {
        col: usize,
        val: R,
        cost: R,
        entries: []ColEntry,
    },
    dual_fixed_var: struct {
        col: usize,
        val: R,
        at_lower: bool,
        old_lo: Bound,
        old_hi: Bound,
        cost: R,
        entries: []ColEntry,
    },
    singleton_row: struct {
        row: usize,
        col: usize,
        coeff: R,
        old_lo: Bound,
        old_hi: Bound,
        new_lo: Bound,
        new_hi: Bound,
        row_lo: Bound,
        row_hi: Bound,
        lo_tightened: bool,
        hi_tightened: bool,
    },
    parallel_row: struct {
        keep_row: usize,
        drop_row: usize,
        lambda: R, // a_{drop} = lambda * a_{keep}
        old_lo1: Bound,
        old_hi1: Bound,
        new_lo1: Bound,
        new_hi1: Bound,
        drop_lo: Bound,
        drop_hi: Bound,
        lo_from_drop: bool,
        hi_from_drop: bool,
    },
    doubleton_eq: struct {
        row: usize,
        elim_var: usize,
        keep_var: usize,
        a1: R,
        a2: R,
        rhs: R,
        alpha: R, // x1 = beta + alpha * x2
        beta: R,
        old_c1: R,
        old_lo1: Bound,
        old_hi1: Bound,
        old_lo2: Bound,
        old_hi2: Bound,
        new_lo2: Bound,
        new_hi2: Bound,
        lo2_from_elim: bool,
        hi2_from_elim: bool,
        col1_entries: []ColEntry, // active rows k != row containing elim_var
    },
    implied_free_col: struct {
        row: usize,
        col: usize,
        coeff: R,
        cost: R,
        rhs: R, // active bound of row (L=U for eq, U for <=, L for >=)
        is_equality: bool,
        active_is_upper: bool,
        row_terms: []RowTerm, // other terms (k != col) in row
    },
    forcing_row: struct {
        row: usize,
        force_upper: bool, // true: min_act == U_i; false: max_act == L_i
        is_equality: bool,
        vars: []ForcedVarInfo,
    },

    fn deinit(s: *Step, g: Allocator) void {
        switch (s.*) {
            .fixed_var => |fv| g.free(fv.entries),
            .dual_fixed_var => |dv| g.free(dv.entries),
            .doubleton_eq => |de| g.free(de.col1_entries),
            .implied_free_col => |ic| g.free(ic.row_terms),
            .forcing_row => |fr| {
                for (fr.vars) |v| g.free(v.col_entries);
                g.free(fr.vars);
            },
            else => {},
        }
    }
};

const InfeasWitnessKind = enum {
    none,
    direct_var_bound,
    direct_row_bound,
    row_farkas,
    integer_only,
};

pub const OptimalPostsolve = struct {
    allocator: Allocator,
    x: []f64,
    y: []f64,
    rc: []f64,
    basis: ?[]usize = null,
    col_status: ?[]VarStatus = null,

    pub fn deinit(p: *OptimalPostsolve) void {
        const g = p.allocator;
        g.free(p.x);
        g.free(p.y);
        g.free(p.rc);
        if (p.basis) |b| g.free(b);
        if (p.col_status) |cs| g.free(cs);
        p.* = undefined;
    }
};

pub const UnboundedPostsolve = struct {
    allocator: Allocator,
    x: []f64,
    ray: []f64,

    pub fn deinit(p: *UnboundedPostsolve) void {
        const g = p.allocator;
        g.free(p.x);
        g.free(p.ray);
        p.* = undefined;
    }
};

pub const Result = struct {
    allocator: Allocator,
    source: model.Model,
    reduced: model.Model,
    status: Status,
    var_map: []?usize,
    row_map: []?usize,
    steps: []Step,
    infeas_kind: InfeasWitnessKind = .none,
    infeas_farkas: ?[]f64 = null,
    stats: Stats = .{},

    pub fn deinit(r: *Result) void {
        const g = r.allocator;
        for (r.steps) |*st| st.deinit(g);
        g.free(r.steps);
        g.free(r.var_map);
        g.free(r.row_map);
        if (r.infeas_farkas) |f| g.free(f);
        r.reduced.deinit();
        r.source.deinit();
        r.* = undefined;
    }

    pub fn matches(r: *const Result, m: *const model.Model) bool {
        return sameModel(&r.source, m);
    }

    /// Independent structural check of the presolve artifact against live `m`.
    pub fn verify(r: *const Result, m: *const model.Model) bool {
        if (!r.matches(m)) return false;
        validateLinearModel(m) catch return false;
        validateLinearModel(&r.reduced) catch return false;
        const n_orig = m.variables.items.len;
        const m_orig = m.constraints.items.len;
        if (r.var_map.len != n_orig or r.row_map.len != m_orig) return false;
        if (r.reduced.objective_sense != m.objective_sense) return false;
        var mapped_vars: usize = 0;
        for (r.var_map) |opt| {
            if (opt) |idx| {
                if (idx >= r.reduced.variables.items.len) return false;
                mapped_vars += 1;
            }
        }
        if (mapped_vars != r.reduced.variables.items.len) return false;
        var mapped_rows: usize = 0;
        for (r.row_map) |opt| {
            if (opt) |idx| {
                if (idx >= r.reduced.constraints.items.len) return false;
                mapped_rows += 1;
            }
        }
        if (mapped_rows != r.reduced.constraints.items.len) return false;
        switch (r.status) {
            .unchanged => {
                if (r.steps.len != 0 or r.infeas_kind != .none) return false;
                if (r.reduced.variables.items.len != n_orig or r.reduced.constraints.items.len != m_orig) return false;
            },
            .reduced => {
                if (r.steps.len == 0 or r.infeas_kind != .none) return false;
            },
            .infeasible => {
                if (r.infeas_kind == .none) return false;
            },
        }
        return true;
    }

    /// Reconstructs original primal `x` from a reduced primal solution `x_red` (for MILP / LP).
    pub fn postsolvePrimal(r: *const Result, g: Allocator, x_red: []const f64) ![]f64 {
        const n_orig = r.source.variables.items.len;
        if (x_red.len != r.reduced.variables.items.len) return error.DimensionMismatch;
        for (x_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;

        const x = try g.alloc(f64, n_orig);
        errdefer g.free(x);
        @memset(x, 0.0);
        for (r.var_map, 0..) |opt, j| {
            if (opt) |jr| x[j] = canonZero(x_red[jr]);
        }

        var si = r.steps.len;
        while (si > 0) {
            si -= 1;
            switch (r.steps[si]) {
                .empty_row, .redundant_row, .singleton_row, .parallel_row => {},
                .fixed_var => |fv| {
                    x[fv.col] = canonZero(try fv.val.toF64Exact());
                },
                .dual_fixed_var => |dv| {
                    x[dv.col] = canonZero(try dv.val.toF64Exact());
                },
                .doubleton_eq => |de| {
                    var sum = cert.Sum{};
                    sum.add(rToF64(de.beta), 1.0);
                    sum.add(rToF64(de.alpha), x[de.keep_var]);
                    const val = sum.value() orelse return error.NumericOverflow;
                    x[de.elim_var] = canonZero(if (r.source.variables.items[de.elim_var].kind != .continuous) @round(val) else val);
                },
                .implied_free_col => |ic| {
                    var sum = cert.Sum{};
                    sum.add(rToF64(ic.rhs), 1.0);
                    for (ic.row_terms) |rt| {
                        sum.add(-rToF64(rt.coeff), x[rt.col]);
                    }
                    const num = sum.value() orelse return error.NumericOverflow;
                    const a_ij = rToF64(ic.coeff);
                    const val = num / a_ij;
                    if (!std.math.isFinite(val)) return error.NumericOverflow;
                    x[ic.col] = canonZero(val);
                },
                .forcing_row => |fr| {
                    for (fr.vars) |fv| {
                        x[fv.col] = canonZero(try fv.val.toF64Exact());
                    }
                },
            }
        }
        return x;
    }

    /// Reconstructs full original primal `x`, dual `y`, reduced costs `rc`, and (when
    /// `red_col_status` is provided) a full-rank original `BoundedBasis` (`basis` + `col_status`).
    pub fn postsolveOptimal(
        r: *const Result,
        g: Allocator,
        x_red: []const f64,
        y_red: []const f64,
        red_col_status: ?[]const VarStatus,
    ) !OptimalPostsolve {
        @setFloatMode(.strict);
        const n_orig = r.source.variables.items.len;
        const m_orig = r.source.constraints.items.len;
        const n_red = r.reduced.variables.items.len;
        const m_red = r.reduced.constraints.items.len;
        if (x_red.len != n_red or y_red.len != m_red) return error.DimensionMismatch;
        if (red_col_status) |cs| {
            if (cs.len != n_red + m_red) return error.DimensionMismatch;
        }
        for (x_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        for (y_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;

        const x = try g.alloc(f64, n_orig);
        var x_owned = true;
        errdefer if (x_owned) g.free(x);
        @memset(x, 0.0);

        const y = try g.alloc(f64, m_orig);
        var y_owned = true;
        errdefer if (y_owned) g.free(y);
        @memset(y, 0.0);

        const rc = try g.alloc(f64, n_orig);
        var rc_owned = true;
        errdefer if (rc_owned) g.free(rc);
        @memset(rc, 0.0);

        for (r.var_map, 0..) |opt, j| {
            if (opt) |jr| x[j] = canonZero(x_red[jr]);
        }
        for (r.row_map, 0..) |opt, i| {
            if (opt) |ir| y[i] = canonZero(y_red[ir]);
        }
        for (r.var_map, 0..) |opt, j| {
            if (opt) |jr| {
                var s = cert.Sum{};
                s.add(r.reduced.variables.items[jr].cost, 1.0);
                for (r.reduced.constraints.items, y_red) |row, yv| {
                    if (yv == 0.0) continue;
                    for (row.terms) |t| {
                        if (t.variable == jr) {
                            s.add(-yv, t.coefficient);
                            break;
                        }
                    }
                }
                rc[j] = canonZero(s.value() orelse return error.NumericOverflow);
            }
        }

        var col_status_opt: ?[]VarStatus = null;
        var cs_owned = false;
        errdefer if (cs_owned) if (col_status_opt) |cs| g.free(cs);

        if (red_col_status) |rcs| {
            const cs = try g.alloc(VarStatus, n_orig + m_orig);
            @memset(cs, .fixed);
            for (r.var_map, 0..) |opt, j| {
                if (opt) |jr| cs[j] = rcs[jr];
            }
            for (r.row_map, 0..) |opt, i| {
                if (opt) |ir| cs[n_orig + i] = rcs[n_red + ir];
            }
            col_status_opt = cs;
            cs_owned = true;
        }

        var si = r.steps.len;
        while (si > 0) {
            si -= 1;
            switch (r.steps[si]) {
                .empty_row => |er| {
                    y[er.row] = 0.0;
                    if (col_status_opt) |cs| cs[n_orig + er.row] = .basic;
                },
                .redundant_row => |rr| {
                    y[rr.row] = 0.0;
                    if (col_status_opt) |cs| cs[n_orig + rr.row] = .basic;
                },
                .fixed_var => |fv| {
                    x[fv.col] = canonZero(try fv.val.toF64Exact());
                    var s = cert.Sum{};
                    s.add(rToF64(fv.cost), 1.0);
                    for (fv.entries) |e| {
                        if (y[e.row] != 0.0) s.add(-y[e.row], rToF64(e.coeff));
                    }
                    rc[fv.col] = canonZero(s.value() orelse return error.NumericOverflow);
                    if (col_status_opt) |cs| cs[fv.col] = .fixed;
                },
                .dual_fixed_var => |dv| {
                    x[dv.col] = canonZero(try dv.val.toF64Exact());
                    var s = cert.Sum{};
                    s.add(rToF64(dv.cost), 1.0);
                    for (dv.entries) |e| {
                        if (y[e.row] != 0.0) s.add(-y[e.row], rToF64(e.coeff));
                    }
                    rc[dv.col] = canonZero(s.value() orelse return error.NumericOverflow);
                    if (col_status_opt) |cs| {
                        const eq_bounds = (try boundCmp(dv.old_lo, dv.old_hi)) == .eq and dv.old_lo.isFinite();
                        cs[dv.col] = if (eq_bounds) .fixed else if (dv.at_lower) .at_lower else .at_upper;
                    }
                },
                .singleton_row => |sr| {
                    const j = sr.col;
                    const a_ij = rToF64(sr.coeff);
                    const rc_j = rc[j];
                    const old_eq = (try boundCmp(sr.old_lo, sr.old_hi)) == .eq and sr.old_lo.isFinite();
                    const row_eq = (try boundCmp(sr.row_lo, sr.row_hi)) == .eq and sr.row_lo.isFinite();
                    const xj = x[j];
                    const new_lo_f = sr.new_lo.toF64Approx();
                    const new_hi_f = sr.new_hi.toF64Approx();
                    const old_lo_f = sr.old_lo.toF64Approx();
                    const old_hi_f = sr.old_hi.toF64Approx();

                    const at_new_lo = sr.lo_tightened and sr.new_lo.isFinite() and @abs(xj - new_lo_f) <= 1e-9 * (1.0 + @abs(new_lo_f));
                    const at_new_hi = sr.hi_tightened and sr.new_hi.isFinite() and @abs(xj - new_hi_f) <= 1e-9 * (1.0 + @abs(new_hi_f));

                    var transfer_lo = false;
                    var transfer_hi = false;
                    if (at_new_lo and rc_j > 0.0) {
                        transfer_lo = true;
                    } else if (at_new_hi and rc_j < 0.0) {
                        transfer_hi = true;
                    } else if (col_status_opt) |cs| {
                        if (cs[j] != .basic and !old_eq) {
                            const at_old_lo = sr.old_lo.isFinite() and @abs(xj - old_lo_f) <= 1e-9 * (1.0 + @abs(old_lo_f));
                            const at_old_hi = sr.old_hi.isFinite() and @abs(xj - old_hi_f) <= 1e-9 * (1.0 + @abs(old_hi_f));
                            if (at_new_lo and !at_old_lo) {
                                transfer_lo = true;
                            } else if (at_new_hi and !at_old_hi) {
                                transfer_hi = true;
                            }
                        }
                    }

                    if (transfer_lo or transfer_hi) {
                        const yi = rc_j / a_ij;
                        if (!std.math.isFinite(yi)) return error.NumericOverflow;
                        y[sr.row] = canonZero(yi);
                        rc[j] = 0.0;
                        if (col_status_opt) |cs| {
                            if (cs[j] != .basic) {
                                cs[j] = .basic;
                                if (row_eq) {
                                    cs[n_orig + sr.row] = .fixed;
                                } else if (transfer_lo) {
                                    cs[n_orig + sr.row] = if (a_ij > 0.0) .at_lower else .at_upper;
                                } else {
                                    cs[n_orig + sr.row] = if (a_ij > 0.0) .at_upper else .at_lower;
                                }
                            } else {
                                cs[n_orig + sr.row] = .basic;
                            }
                        }
                    } else {
                        y[sr.row] = 0.0;
                        if (col_status_opt) |cs| {
                            cs[n_orig + sr.row] = .basic;
                            if (cs[j] == .fixed and !old_eq) {
                                if (sr.old_lo.isFinite() and @abs(xj - old_lo_f) <= 1e-9 * (1.0 + @abs(old_lo_f))) {
                                    cs[j] = .at_lower;
                                } else if (sr.old_hi.isFinite() and @abs(xj - old_hi_f) <= 1e-9 * (1.0 + @abs(old_hi_f))) {
                                    cs[j] = .at_upper;
                                } else {
                                    cs[j] = .free_zero;
                                }
                            }
                        }
                    }
                },
                .parallel_row => |pr| {
                    const lam = rToF64(pr.lambda);
                    const y1 = y[pr.keep_row];
                    const old1_eq = (try boundCmp(pr.old_lo1, pr.old_hi1)) == .eq and pr.old_lo1.isFinite();
                    const drop_eq = (try boundCmp(pr.drop_lo, pr.drop_hi)) == .eq and pr.drop_lo.isFinite();

                    var move_lo = (y1 > 0.0 and pr.lo_from_drop);
                    var move_hi = (y1 < 0.0 and pr.hi_from_drop);
                    if (!move_lo and !move_hi) {
                        if (col_status_opt) |cs| {
                            const s1 = cs[n_orig + pr.keep_row];
                            if (s1 != .basic and !old1_eq) {
                                if (s1 == .at_lower and pr.lo_from_drop) {
                                    move_lo = true;
                                } else if (s1 == .at_upper and pr.hi_from_drop) {
                                    move_hi = true;
                                } else if (s1 == .fixed) {
                                    if (pr.lo_from_drop) move_lo = true else if (pr.hi_from_drop) move_hi = true;
                                }
                            }
                        }
                    }

                    if (move_lo or move_hi) {
                        const y2 = y1 / lam;
                        if (!std.math.isFinite(y2)) return error.NumericOverflow;
                        y[pr.drop_row] = canonZero(y2);
                        y[pr.keep_row] = 0.0;
                        if (col_status_opt) |cs| {
                            if (cs[n_orig + pr.keep_row] != .basic) {
                                cs[n_orig + pr.keep_row] = .basic;
                                if (drop_eq) {
                                    cs[n_orig + pr.drop_row] = .fixed;
                                } else if (move_lo) {
                                    cs[n_orig + pr.drop_row] = if (lam > 0.0) .at_lower else .at_upper;
                                } else {
                                    cs[n_orig + pr.drop_row] = if (lam > 0.0) .at_upper else .at_lower;
                                }
                            } else {
                                cs[n_orig + pr.drop_row] = .basic;
                            }
                        }
                    } else {
                        y[pr.drop_row] = 0.0;
                        if (col_status_opt) |cs| {
                            cs[n_orig + pr.drop_row] = .basic;
                            if (cs[n_orig + pr.keep_row] == .fixed and !old1_eq) {
                                if (pr.old_lo1.isFinite() and (try boundCmp(pr.new_lo1, pr.old_lo1)) == .eq) {
                                    cs[n_orig + pr.keep_row] = .at_lower;
                                } else if (pr.old_hi1.isFinite() and (try boundCmp(pr.new_hi1, pr.old_hi1)) == .eq) {
                                    cs[n_orig + pr.keep_row] = .at_upper;
                                }
                            }
                        }
                    }
                },
                .doubleton_eq => |de| {
                    const j1 = de.elim_var;
                    const j2 = de.keep_var;
                    const a1 = rToF64(de.a1);
                    const alpha = rToF64(de.alpha);
                    const beta = rToF64(de.beta);

                    var px = cert.Sum{};
                    px.add(beta, 1.0);
                    px.add(alpha, x[j2]);
                    x[j1] = canonZero(px.value() orelse return error.NumericOverflow);

                    var r1_sum = cert.Sum{};
                    r1_sum.add(rToF64(de.old_c1), 1.0);
                    for (de.col1_entries) |e| {
                        if (y[e.row] != 0.0) r1_sum.add(-y[e.row], rToF64(e.coeff));
                    }
                    const r1_0 = r1_sum.value() orelse return error.NumericOverflow;
                    const rc2_red = rc[j2];

                    const old1_eq = (try boundCmp(de.old_lo1, de.old_hi1)) == .eq and de.old_lo1.isFinite();
                    const old2_eq = (try boundCmp(de.old_lo2, de.old_hi2)) == .eq and de.old_lo2.isFinite();
                    const x2 = x[j2];
                    const new_lo2_f = de.new_lo2.toF64Approx();
                    const new_hi2_f = de.new_hi2.toF64Approx();
                    const old_lo2_f = de.old_lo2.toF64Approx();
                    const old_hi2_f = de.old_hi2.toF64Approx();
                    const at_new_lo2 = de.lo2_from_elim and de.new_lo2.isFinite() and @abs(x2 - new_lo2_f) <= 1e-9 * (1.0 + @abs(new_lo2_f));
                    const at_new_hi2 = de.hi2_from_elim and de.new_hi2.isFinite() and @abs(x2 - new_hi2_f) <= 1e-9 * (1.0 + @abs(new_hi2_f));

                    var x1_at_lo = false;
                    var x1_at_hi = false;
                    var transfer_to_x1 = false;

                    if (at_new_lo2 and rc2_red > 0.0) {
                        transfer_to_x1 = true;
                        x1_at_lo = alpha > 0.0;
                        x1_at_hi = alpha < 0.0;
                    } else if (at_new_hi2 and rc2_red < 0.0) {
                        transfer_to_x1 = true;
                        x1_at_hi = alpha > 0.0;
                        x1_at_lo = alpha < 0.0;
                    } else if (col_status_opt) |cs| {
                        if (cs[j2] != .basic and !old2_eq) {
                            const at_old_lo2 = de.old_lo2.isFinite() and @abs(x2 - old_lo2_f) <= 1e-9 * (1.0 + @abs(old_lo2_f));
                            const at_old_hi2 = de.old_hi2.isFinite() and @abs(x2 - old_hi2_f) <= 1e-9 * (1.0 + @abs(old_hi2_f));
                            if (at_new_lo2 and !at_old_lo2) {
                                transfer_to_x1 = true;
                                x1_at_lo = alpha > 0.0;
                                x1_at_hi = alpha < 0.0;
                            } else if (at_new_hi2 and !at_old_hi2) {
                                transfer_to_x1 = true;
                                x1_at_hi = alpha > 0.0;
                                x1_at_lo = alpha < 0.0;
                            }
                        }
                    }

                    if (transfer_to_x1) {
                        const rc1_new = rc2_red / alpha;
                        const yi = (r1_0 - rc1_new) / a1;
                        if (!std.math.isFinite(rc1_new) or !std.math.isFinite(yi)) return error.NumericOverflow;
                        y[de.row] = canonZero(yi);
                        rc[j1] = canonZero(rc1_new);
                        rc[j2] = 0.0;
                        if (col_status_opt) |cs| {
                            cs[n_orig + de.row] = .fixed;
                            if (cs[j2] != .basic) {
                                cs[j2] = .basic;
                                cs[j1] = if (old1_eq) .fixed else if (x1_at_lo) .at_lower else .at_upper;
                            } else {
                                cs[j1] = .basic;
                            }
                        }
                    } else {
                        const yi = r1_0 / a1;
                        if (!std.math.isFinite(yi)) return error.NumericOverflow;
                        y[de.row] = canonZero(yi);
                        rc[j1] = 0.0;
                        if (col_status_opt) |cs| {
                            cs[n_orig + de.row] = .fixed;
                            cs[j1] = .basic;
                            if (cs[j2] == .fixed and !old2_eq) {
                                if (de.old_lo2.isFinite() and @abs(x2 - old_lo2_f) <= 1e-9 * (1.0 + @abs(old_lo2_f))) {
                                    cs[j2] = .at_lower;
                                } else if (de.old_hi2.isFinite() and @abs(x2 - old_hi2_f) <= 1e-9 * (1.0 + @abs(old_hi2_f))) {
                                    cs[j2] = .at_upper;
                                } else {
                                    cs[j2] = .free_zero;
                                }
                            }
                        }
                    }
                },
                .implied_free_col => |ic| {
                    const a_ij = rToF64(ic.coeff);
                    var num_sum = cert.Sum{};
                    num_sum.add(rToF64(ic.rhs), 1.0);
                    for (ic.row_terms) |rt| {
                        num_sum.add(-rToF64(rt.coeff), x[rt.col]);
                    }
                    const num = num_sum.value() orelse return error.NumericOverflow;
                    const xj = num / a_ij;
                    const yi = rToF64(ic.cost) / a_ij;
                    if (!std.math.isFinite(xj) or !std.math.isFinite(yi)) return error.NumericOverflow;
                    x[ic.col] = canonZero(xj);
                    y[ic.row] = canonZero(yi);
                    rc[ic.col] = 0.0;
                    if (col_status_opt) |cs| {
                        cs[ic.col] = .basic;
                        cs[n_orig + ic.row] = if (ic.is_equality)
                            .fixed
                        else if (ic.active_is_upper)
                            .at_upper
                        else
                            .at_lower;
                    }
                },
                .forcing_row => |fr| {
                    const r0_vals = try g.alloc(f64, fr.vars.len);
                    defer g.free(r0_vals);

                    var yi: f64 = 0.0;
                    var best_k: ?usize = null;
                    for (fr.vars, 0..) |fv, k| {
                        x[fv.col] = canonZero(try fv.val.toF64Exact());
                        var s = cert.Sum{};
                        s.add(rToF64(fv.cost), 1.0);
                        for (fv.col_entries) |e| {
                            if (y[e.row] != 0.0) s.add(-y[e.row], rToF64(e.coeff));
                        }
                        const r0 = s.value() orelse return error.NumericOverflow;
                        r0_vals[k] = r0;
                        if (fv.was_fixed) continue;
                        const a_ik = rToF64(fv.coeff);
                        const ratio = r0 / a_ik;
                        if (!std.math.isFinite(ratio)) return error.NumericOverflow;
                        if (fr.force_upper) {
                            if (ratio < yi) {
                                yi = ratio;
                                best_k = k;
                            }
                        } else {
                            if (ratio > yi) {
                                yi = ratio;
                                best_k = k;
                            }
                        }
                    }
                    y[fr.row] = canonZero(yi);
                    for (fr.vars, 0..) |fv, k| {
                        var s = cert.Sum{};
                        s.add(r0_vals[k], 1.0);
                        s.add(-yi, rToF64(fv.coeff));
                        rc[fv.col] = canonZero(s.value() orelse return error.NumericOverflow);
                    }
                    if (col_status_opt) |cs| {
                        for (fr.vars) |fv| {
                            cs[fv.col] = if (fv.was_fixed) .fixed else if (fv.at_lower) .at_lower else .at_upper;
                        }
                        if (best_k) |bk| {
                            cs[fr.vars[bk].col] = .basic;
                            cs[n_orig + fr.row] = if (fr.is_equality)
                                .fixed
                            else if (fr.force_upper)
                                .at_upper
                            else
                                .at_lower;
                        } else {
                            cs[n_orig + fr.row] = .basic;
                        }
                    }
                },
            }
        }

        for (r.source.variables.items, 0..) |vd, j| {
            var s = cert.Sum{};
            s.add(vd.cost, 1.0);
            for (r.source.constraints.items, y) |row, yv| {
                if (yv == 0.0) continue;
                for (row.terms) |t| {
                    if (t.variable == j) {
                        s.add(-yv, t.coefficient);
                        break;
                    }
                }
            }
            rc[j] = canonZero(s.value() orelse return error.NumericOverflow);
        }

        var basis_opt: ?[]usize = null;
        if (col_status_opt) |cs| {
            var count: usize = 0;
            for (cs) |st| if (st == .basic) {
                count += 1;
            };
            if (count == m_orig) {
                const basis = try g.alloc(usize, m_orig);
                var idx: usize = 0;
                for (cs, 0..) |st, col| {
                    if (st == .basic) {
                        basis[idx] = col;
                        idx += 1;
                    }
                }
                basis_opt = basis;
            } else {
                g.free(cs);
                col_status_opt = null;
                cs_owned = false;
            }
        }

        x_owned = false;
        y_owned = false;
        rc_owned = false;
        cs_owned = false;
        return .{
            .allocator = g,
            .x = x,
            .y = y,
            .rc = rc,
            .basis = basis_opt,
            .col_status = col_status_opt,
        };
    }

    pub fn postsolveInfeasible(r: *const Result, g: Allocator, f_red_opt: ?[]const f64) !?[]f64 {
        @setFloatMode(.strict);
        const m_orig = r.source.constraints.items.len;
        const n_orig = r.source.variables.items.len;

        if (r.status == .infeasible) {
            if (r.infeas_farkas) |f_pre| {
                return try g.dupe(f64, f_pre);
            }
            return null;
        }

        const f_red = f_red_opt orelse return null;
        if (f_red.len != r.reduced.constraints.items.len) return error.DimensionMismatch;
        for (f_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;

        const f = try g.alloc(f64, m_orig);
        errdefer g.free(f);
        @memset(f, 0.0);
        for (r.row_map, 0..) |opt, i| {
            if (opt) |ir| f[i] = canonZero(f_red[ir]);
        }

        const s_col = try g.alloc(f64, n_orig);
        defer g.free(s_col);
        @memset(s_col, 0.0);
        for (r.var_map, 0..) |opt, j| {
            if (opt) |jr| {
                var acc = cert.Sum{};
                for (r.reduced.constraints.items, f_red) |row, fv| {
                    if (fv == 0.0) continue;
                    for (row.terms) |t| {
                        if (t.variable == jr) {
                            acc.add(t.coefficient, fv);
                            break;
                        }
                    }
                }
                s_col[j] = canonZero(acc.value() orelse return error.NumericOverflow);
            }
        }

        try unwindFarkasSteps(g, r.steps, f, s_col);
        return f;
    }

    pub fn postsolveUnbounded(
        r: *const Result,
        g: Allocator,
        x_red: []const f64,
        ray_red: []const f64,
    ) !UnboundedPostsolve {
        @setFloatMode(.strict);
        const n_orig = r.source.variables.items.len;
        const n_red = r.reduced.variables.items.len;
        if (x_red.len != n_red or ray_red.len != n_red) return error.DimensionMismatch;
        for (x_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        for (ray_red) |v| if (!std.math.isFinite(v)) return error.NonFinite;

        const x = try g.alloc(f64, n_orig);
        var x_owned = true;
        errdefer if (x_owned) g.free(x);
        @memset(x, 0.0);

        const ray = try g.alloc(f64, n_orig);
        var ray_owned = true;
        errdefer if (ray_owned) g.free(ray);
        @memset(ray, 0.0);

        for (r.var_map, 0..) |opt, j| {
            if (opt) |jr| {
                x[j] = canonZero(x_red[jr]);
                ray[j] = canonZero(ray_red[jr]);
            }
        }

        var si = r.steps.len;
        while (si > 0) {
            si -= 1;
            switch (r.steps[si]) {
                .empty_row, .redundant_row, .singleton_row, .parallel_row => {},
                .fixed_var => |fv| {
                    x[fv.col] = canonZero(try fv.val.toF64Exact());
                    ray[fv.col] = 0.0;
                },
                .dual_fixed_var => |dv| {
                    x[dv.col] = canonZero(try dv.val.toF64Exact());
                    ray[dv.col] = 0.0;
                },
                .doubleton_eq => |de| {
                    const alpha = rToF64(de.alpha);
                    const beta = rToF64(de.beta);
                    var sx = cert.Sum{};
                    sx.add(beta, 1.0);
                    sx.add(alpha, x[de.keep_var]);
                    x[de.elim_var] = canonZero(sx.value() orelse return error.NumericOverflow);

                    var sr = cert.Sum{};
                    sr.add(alpha, ray[de.keep_var]);
                    ray[de.elim_var] = canonZero(sr.value() orelse return error.NumericOverflow);
                },
                .implied_free_col => |ic| {
                    const a_ij = rToF64(ic.coeff);
                    var sx = cert.Sum{};
                    sx.add(rToF64(ic.rhs), 1.0);
                    var sr = cert.Sum{};
                    for (ic.row_terms) |rt| {
                        const a_ik = rToF64(rt.coeff);
                        sx.add(-a_ik, x[rt.col]);
                        sr.add(-a_ik, ray[rt.col]);
                    }
                    const xj = (sx.value() orelse return error.NumericOverflow) / a_ij;
                    const rj = (sr.value() orelse return error.NumericOverflow) / a_ij;
                    if (!std.math.isFinite(xj) or !std.math.isFinite(rj)) return error.NumericOverflow;
                    x[ic.col] = canonZero(xj);
                    ray[ic.col] = canonZero(rj);
                },
                .forcing_row => |fr| {
                    for (fr.vars) |fv| {
                        x[fv.col] = canonZero(try fv.val.toF64Exact());
                        ray[fv.col] = 0.0;
                    }
                },
            }
        }

        x_owned = false;
        ray_owned = false;
        return .{ .allocator = g, .x = x, .ray = ray };
    }
};

fn unwindFarkasSteps(g: Allocator, steps: []const Step, f: []f64, s_col: []f64) !void {
    @setFloatMode(.strict);
    var si = steps.len;
    while (si > 0) {
        si -= 1;
        switch (steps[si]) {
            .empty_row => |er| {
                f[er.row] = 0.0;
            },
            .redundant_row => |rr| {
                f[rr.row] = 0.0;
            },
            .fixed_var => |fv| {
                var acc = cert.Sum{};
                for (fv.entries) |e| {
                    if (f[e.row] != 0.0) acc.add(rToF64(e.coeff), f[e.row]);
                }
                s_col[fv.col] = canonZero(acc.value() orelse return error.NumericOverflow);
            },
            .dual_fixed_var => |dv| {
                var acc = cert.Sum{};
                for (dv.entries) |e| {
                    if (f[e.row] != 0.0) acc.add(rToF64(e.coeff), f[e.row]);
                }
                s_col[dv.col] = canonZero(acc.value() orelse return error.NumericOverflow);
            },
            .singleton_row => |sr| {
                const sj = s_col[sr.col];
                const a_ij = rToF64(sr.coeff);
                if ((sj > 0.0 and sr.lo_tightened) or (sj < 0.0 and sr.hi_tightened)) {
                    const fi = -sj / a_ij;
                    if (!std.math.isFinite(fi)) return error.NumericOverflow;
                    f[sr.row] = canonZero(fi);
                    s_col[sr.col] = 0.0;
                } else {
                    f[sr.row] = 0.0;
                }
            },
            .parallel_row => |pr| {
                const f1 = f[pr.keep_row];
                const lam = rToF64(pr.lambda);
                if ((f1 < 0.0 and pr.lo_from_drop) or (f1 > 0.0 and pr.hi_from_drop)) {
                    const f2 = f1 / lam;
                    if (!std.math.isFinite(f2)) return error.NumericOverflow;
                    f[pr.drop_row] = canonZero(f2);
                    f[pr.keep_row] = 0.0;
                } else {
                    f[pr.drop_row] = 0.0;
                }
            },
            .doubleton_eq => |de| {
                const a1 = rToF64(de.a1);
                const alpha = rToF64(de.alpha);
                var s1_sum = cert.Sum{};
                for (de.col1_entries) |e| {
                    if (f[e.row] != 0.0) s1_sum.add(rToF64(e.coeff), f[e.row]);
                }
                const s1_0 = s1_sum.value() orelse return error.NumericOverflow;
                const s2_red = s_col[de.keep_var];
                if ((s2_red > 0.0 and de.lo2_from_elim) or (s2_red < 0.0 and de.hi2_from_elim)) {
                    const s1_new = s2_red / alpha;
                    const fi = (s1_new - s1_0) / a1;
                    if (!std.math.isFinite(s1_new) or !std.math.isFinite(fi)) return error.NumericOverflow;
                    f[de.row] = canonZero(fi);
                    s_col[de.elim_var] = canonZero(s1_new);
                    s_col[de.keep_var] = 0.0;
                } else {
                    const fi = -s1_0 / a1;
                    if (!std.math.isFinite(fi)) return error.NumericOverflow;
                    f[de.row] = canonZero(fi);
                    s_col[de.elim_var] = 0.0;
                }
            },
            .implied_free_col => |ic| {
                f[ic.row] = 0.0;
                s_col[ic.col] = 0.0;
            },
            .forcing_row => |fr| {
                const s0_vals = try g.alloc(f64, fr.vars.len);
                defer g.free(s0_vals);

                var fi: f64 = 0.0;
                for (fr.vars, 0..) |fv, k| {
                    var acc = cert.Sum{};
                    for (fv.col_entries) |e| {
                        if (f[e.row] != 0.0) acc.add(rToF64(e.coeff), f[e.row]);
                    }
                    const s0 = acc.value() orelse return error.NumericOverflow;
                    s0_vals[k] = s0;
                    if (fv.was_fixed) continue;
                    const a_ik = rToF64(fv.coeff);
                    const ratio = -s0 / a_ik;
                    if (!std.math.isFinite(ratio)) return error.NumericOverflow;
                    if (fr.force_upper) {
                        if (ratio > fi) fi = ratio;
                    } else {
                        if (ratio < fi) fi = ratio;
                    }
                }
                f[fr.row] = canonZero(fi);
                for (fr.vars, 0..) |fv, k| {
                    var acc = cert.Sum{};
                    acc.add(s0_vals[k], 1.0);
                    acc.add(rToF64(fv.coeff), fi);
                    s_col[fv.col] = canonZero(acc.value() orelse return error.NumericOverflow);
                }
            },
        }
    }
}

pub fn buildCanonicalFarkasFromSigned(
    m_src: *const model.Model,
    can: *const model.Canonical,
    f_orig: []const f64,
    can_f: []f64,
    tol: f64,
) bool {
    @setFloatMode(.strict);
    const m_orig = m_src.constraints.items.len;
    if (f_orig.len != m_orig or can_f.len != can.m) return false;
    for (f_orig) |v| if (!std.math.isFinite(v)) return false;

    @memset(can_f, 0.0);
    for (0..can.m) |ci| {
        const rs = can.row_source[ci];
        if (rs >= 0) {
            const ri: usize = @intCast(rs);
            const fv = f_orig[ri];
            if (can.row_sign[ci] > 0.0) {
                can_f[ci] = if (fv > 0.0) fv else 0.0;
            } else {
                can_f[ci] = if (fv < 0.0) -fv else 0.0;
            }
        }
    }

    for (0..can.m) |ci| {
        if (can.row_source[ci] < 0) {
            if (can.row_variable[ci]) |vj| {
                var s_j = cert.Sum{};
                for (0..can.m) |ri| {
                    if (can.row_source[ri] < 0) continue;
                    const w = can_f[ri];
                    if (w == 0.0) continue;
                    const row_id: usize = @intCast(can.row_source[ri]);
                    const sign = can.row_sign[ri];
                    for (m_src.constraints.items[row_id].terms) |t| {
                        if (t.variable == vj) {
                            s_j.add(sign * t.coefficient, w);
                            break;
                        }
                    }
                }
                if (!s_j.valid) return false;
                if (s_j.negative and !s_j.zero()) {
                    const sv = s_j.value() orelse return false;
                    const need = -sv;
                    if (!std.math.isFinite(need) or need < 0.0) return false;
                    can_f[ci] = need;
                }
            }
        }
    }

    for (0..can.n) |j| {
        var col_s = cert.Sum{};
        for (0..can.m) |ci| {
            const w = can_f[ci];
            if (w == 0.0) continue;
            const aij = can.a[ci * can.n + j];
            if (aij != 0.0) col_s.add(aij, w);
        }
        if (!col_s.nonNegative()) return false;
    }

    var dot = cert.Sum{};
    var max_f: f64 = 0.0;
    for (can_f, can.b) |w, bi| {
        if (w < 0.0 or !std.math.isFinite(w)) return false;
        if (w != 0.0) {
            dot.add(w, bi);
            max_f = @max(max_f, w);
        }
    }
    if (!dot.valid or !dot.negative or dot.zero()) return false;

    const mag = @abs(dot.value() orelse return false);
    const target = @max(1.0, 2.0 * tol);
    if (mag < target and max_f > 0.0) {
        const shift: i32 = computePow2ScaleShift(mag, max_f, target);
        if (shift > 0) {
            for (can_f) |*w| {
                if (w.* != 0.0) {
                    const sw = std.math.ldexp(w.*, shift);
                    if (!std.math.isFinite(sw)) return false;
                    w.* = sw;
                }
            }
        }
    }
    for (can_f) |*w| w.* = canonZero(w.*);
    return cert.infeasible(can.problem(), can_f, tol);
}

fn computePow2ScaleShift(mag: f64, max_abs_v: f64, target: f64) i32 {
    if (!std.math.isFinite(max_abs_v) or max_abs_v <= 0.0) return 0;
    const max_safe: i32 = 1022 - std.math.frexp(max_abs_v).exponent;
    if (max_safe <= 0) return 0;
    const desired: i32 = if (mag <= 0.0)
        max_safe
    else if (mag < target)
        (std.math.frexp(target).exponent - std.math.frexp(mag).exponent + 1)
    else
        0;
    return @max(@as(i32, 0), @min(@as(i32, 1020), @min(desired, max_safe)));
}

inline fn isNegZero(v: f64) bool {
    return @as(u64, @bitCast(v)) == 0x8000_0000_0000_0000;
}

inline fn canonZero(v: f64) f64 {
    return if (isNegZero(v)) 0.0 else v;
}

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.InvalidObjective;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (std.math.isNan(v.lower) or std.math.isNan(v.upper) or
            v.lower == model.inf or v.upper == -model.inf) return error.InvalidBounds;
        if (!std.math.isFinite(v.cost)) return error.InvalidObjective;
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or
            r.lower == model.inf or r.upper == -model.inf) return error.InvalidBounds;
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

fn sameModel(a: *const model.Model, b: *const model.Model) bool {
    if (a.objective_sense != b.objective_sense) return false;
    if (@as(u64, @bitCast(a.objective_offset)) != @as(u64, @bitCast(b.objective_offset))) return false;
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        a.quadratic.items.len != b.quadratic.items.len or
        a.cones.items.len != b.cones.items.len) return false;
    for (a.variables.items, b.variables.items) |u, v| {
        if (u.kind != v.kind or
            @as(u64, @bitCast(u.lower)) != @as(u64, @bitCast(v.lower)) or
            @as(u64, @bitCast(u.upper)) != @as(u64, @bitCast(v.upper)) or
            @as(u64, @bitCast(u.cost)) != @as(u64, @bitCast(v.cost))) return false;
    }
    for (a.constraints.items, b.constraints.items) |u, v| {
        if (@as(u64, @bitCast(u.lower)) != @as(u64, @bitCast(v.lower)) or
            @as(u64, @bitCast(u.upper)) != @as(u64, @bitCast(v.upper)) or
            u.terms.len != v.terms.len) return false;
        for (u.terms, v.terms) |tu, tv| {
            if (tu.variable != tv.variable or
                @as(u64, @bitCast(tu.coefficient)) != @as(u64, @bitCast(tv.coefficient))) return false;
        }
    }
    return true;
}

const ClockGuard = struct {
    original: *const model.Model,
    snapshot: *const model.Model,
    clock: ?Clock,
    mutated: bool = false,

    fn check(cg: *ClockGuard) bool {
        if (GuardedClock.upstreamMutated(cg.clock)) cg.mutated = true;
        if (cg.mutated) {
            if (cg.clock) |c| {
                if (GuardedClock.upstream(c)) |parent| parent.rejectSource();
            }
            return false;
        }
        if (!sameModel(cg.original, cg.snapshot)) {
            cg.mutated = true;
            if (cg.clock) |c| {
                if (GuardedClock.upstream(c)) |parent| parent.rejectSource();
            }
            return false;
        }
        return true;
    }

    fn now(cg: *ClockGuard) i128 {
        const c = cg.clock orelse return 0;
        const t = c.now(c.context);
        _ = cg.check();
        return t;
    }

    fn elapsed(cg: *ClockGuard, start: i128) u64 {
        if (cg.clock == null) return 0;
        return clock_guard.elapsedNs(cg.now(), start);
    }

    fn budgetExceeded(cg: *ClockGuard, start: i128, max_ns: ?u64) bool {
        const stopped = GuardedClock.budgetExceeded(cg.clock, max_ns, start);
        _ = cg.check();
        return stopped;
    }
};

// ---------------------------------------------------------------------------
// Working Exact-Rational Problem State
// ---------------------------------------------------------------------------

const WorkRow = struct {
    active: bool = true,
    lo: Bound = .neg_inf,
    hi: Bound = .pos_inf,
    terms: std.ArrayList(RowTerm) = .empty,

    fn deinit(wr: *WorkRow, g: Allocator) void {
        wr.terms.deinit(g);
    }

    fn findTerm(wr: *const WorkRow, col: usize) ?usize {
        var lo: usize = 0;
        var hi: usize = wr.terms.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const c = wr.terms.items[mid].col;
            if (c == col) return mid;
            if (c < col) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    fn removeCol(wr: *WorkRow, col: usize) ?R {
        const idx = wr.findTerm(col) orelse return null;
        const val = wr.terms.items[idx].coeff;
        _ = wr.terms.orderedRemove(idx);
        return val;
    }

    fn setOrAddCol(wr: *WorkRow, g: Allocator, col: usize, new_val: R) !void {
        var lo: usize = 0;
        var hi: usize = wr.terms.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const c = wr.terms.items[mid].col;
            if (c == col) {
                if (new_val.isZero()) {
                    _ = wr.terms.orderedRemove(mid);
                } else {
                    wr.terms.items[mid].coeff = new_val;
                }
                return;
            }
            if (c < col) lo = mid + 1 else hi = mid;
        }
        if (!new_val.isZero()) {
            try wr.terms.insert(g, lo, .{ .col = col, .coeff = new_val });
        }
    }
};

const WorkState = struct {
    g: Allocator,
    n: usize,
    m: usize,
    is_milp: bool,
    offset: R,
    var_active: []bool,
    var_lo: []Bound,
    var_hi: []Bound,
    var_cost: []R,
    var_kind: []model.Kind,
    col_rows: []std.ArrayList(usize),
    rows: []WorkRow,
    steps: std.ArrayList(Step) = .empty,
    infeasible: bool = false,
    infeas_kind: InfeasWitnessKind = .none,
    infeas_farkas: ?[]f64 = null,
    has_direct_var_contradiction: bool = false,
    used_int_rounding: bool = false,
    stats: *Stats,

    fn deinit(ws: *WorkState) void {
        const g = ws.g;
        for (ws.steps.items) |*st| st.deinit(g);
        ws.steps.deinit(g);
        if (ws.infeas_farkas) |f| g.free(f);
        for (ws.rows) |*wr| wr.deinit(g);
        g.free(ws.rows);
        for (ws.col_rows) |*cr| cr.deinit(g);
        g.free(ws.col_rows);
        g.free(ws.var_active);
        g.free(ws.var_lo);
        g.free(ws.var_hi);
        g.free(ws.var_cost);
        g.free(ws.var_kind);
    }

    fn init(g: Allocator, src: *const model.Model, relax_integrality: bool, stats: *Stats) !WorkState {
        const n = src.variables.items.len;
        const m = src.constraints.items.len;

        const offset = R.fromF64(src.objective_offset) catch |err| switch (err) {
            error.UnrepresentableDyadic => {
                stats.overflow_skips += 1;
                return error.UnrepresentableModel;
            },
            else => return err,
        };

        const var_active = try g.alloc(bool, n);
        var va_owned = true;
        errdefer if (va_owned) g.free(var_active);
        @memset(var_active, true);

        const var_lo = try g.alloc(Bound, n);
        var vlo_owned = true;
        errdefer if (vlo_owned) g.free(var_lo);

        const var_hi = try g.alloc(Bound, n);
        var vhi_owned = true;
        errdefer if (vhi_owned) g.free(var_hi);

        const var_cost = try g.alloc(R, n);
        var vc_owned = true;
        errdefer if (vc_owned) g.free(var_cost);

        const var_kind = try g.alloc(model.Kind, n);
        var vk_owned = true;
        errdefer if (vk_owned) g.free(var_kind);

        var is_milp = false;
        var has_direct_var_contradiction = false;
        var used_int_rounding = false;
        for (src.variables.items, 0..) |v, j| {
            const eff_kind: model.Kind = if (relax_integrality) .continuous else v.kind;
            var_kind[j] = eff_kind;
            if (eff_kind != .continuous) is_milp = true;
            const raw_lo = Bound.fromLowerF64(v.lower) catch |err| switch (err) {
                error.UnrepresentableDyadic => {
                    stats.overflow_skips += 1;
                    return error.UnrepresentableModel;
                },
                else => return err,
            };
            const raw_hi = Bound.fromUpperF64(v.upper) catch |err| switch (err) {
                error.UnrepresentableDyadic => {
                    stats.overflow_skips += 1;
                    return error.UnrepresentableModel;
                },
                else => return err,
            };
            if ((boundCmp(raw_lo, raw_hi) catch .eq) == .gt) {
                has_direct_var_contradiction = true;
            }
            if (eff_kind != .continuous) {
                // Clamp .binary strictly to [max(lo, 0), min(hi, 1)] and round .integer bounds
                // via checked rational ceil/floor, failing closed on overflow or inexact f64.
                const tlo = tightenIntBound(raw_lo, eff_kind, true) catch |err| switch (err) {
                    error.Overflow => {
                        stats.overflow_skips += 1;
                        return error.UnrepresentableModel;
                    },
                    else => return err,
                };
                const thi = tightenIntBound(raw_hi, eff_kind, false) catch |err| switch (err) {
                    error.Overflow => {
                        stats.overflow_skips += 1;
                        return error.UnrepresentableModel;
                    },
                    else => return err,
                };
                _ = tlo.toF64Exact() catch {
                    stats.inexact_skips += 1;
                    return error.UnrepresentableModel;
                };
                _ = thi.toF64Exact() catch {
                    stats.inexact_skips += 1;
                    return error.UnrepresentableModel;
                };
                if ((boundCmp(tlo, raw_lo) catch .eq) != .eq or (boundCmp(thi, raw_hi) catch .eq) != .eq) {
                    used_int_rounding = true;
                }
                var_lo[j] = tlo;
                var_hi[j] = thi;
            } else {
                var_lo[j] = raw_lo;
                var_hi[j] = raw_hi;
            }
            var_cost[j] = R.fromF64(v.cost) catch |err| switch (err) {
                error.UnrepresentableDyadic => {
                    stats.overflow_skips += 1;
                    return error.UnrepresentableModel;
                },
                else => return err,
            };
        }

        const col_rows = try g.alloc(std.ArrayList(usize), n);
        var cr_owned = true;
        @memset(col_rows, .empty);
        errdefer if (cr_owned) {
            for (col_rows) |*cr| cr.deinit(g);
            g.free(col_rows);
        };

        const rows = try g.alloc(WorkRow, m);
        var rows_owned = true;
        @memset(rows, .{});
        errdefer if (rows_owned) {
            for (rows) |*wr| wr.deinit(g);
            g.free(rows);
        };

        for (src.constraints.items, 0..) |r, i| {
            rows[i].lo = Bound.fromLowerF64(r.lower) catch |err| switch (err) {
                error.UnrepresentableDyadic => {
                    stats.overflow_skips += 1;
                    return error.UnrepresentableModel;
                },
                else => return err,
            };
            rows[i].hi = Bound.fromUpperF64(r.upper) catch |err| switch (err) {
                error.UnrepresentableDyadic => {
                    stats.overflow_skips += 1;
                    return error.UnrepresentableModel;
                },
                else => return err,
            };
            try rows[i].terms.ensureTotalCapacity(g, r.terms.len);
            for (r.terms) |t| {
                const q = R.fromF64(t.coefficient) catch |err| switch (err) {
                    error.UnrepresentableDyadic => {
                        stats.overflow_skips += 1;
                        return error.UnrepresentableModel;
                    },
                    else => return err,
                };
                if (!q.isZero()) {
                    rows[i].terms.appendAssumeCapacity(.{ .col = t.variable, .coeff = q });
                    try col_rows[t.variable].append(g, i);
                }
            }
        }

        va_owned = false;
        vlo_owned = false;
        vhi_owned = false;
        vc_owned = false;
        vk_owned = false;
        cr_owned = false;
        rows_owned = false;
        return .{
            .g = g,
            .n = n,
            .m = m,
            .is_milp = is_milp,
            .offset = offset,
            .var_active = var_active,
            .var_lo = var_lo,
            .var_hi = var_hi,
            .var_cost = var_cost,
            .var_kind = var_kind,
            .col_rows = col_rows,
            .rows = rows,
            .has_direct_var_contradiction = has_direct_var_contradiction,
            .used_int_rounding = used_int_rounding,
            .stats = stats,
        };
    }

    fn removeRowFromCol(ws: *WorkState, col: usize, row: usize) void {
        const list = &ws.col_rows[col];
        for (list.items, 0..) |r, idx| {
            if (r == row) {
                _ = list.swapRemove(idx);
                return;
            }
        }
    }

    fn addRowToColIfMissing(ws: *WorkState, col: usize, row: usize) !void {
        for (ws.col_rows[col].items) |r| if (r == row) return;
        try ws.col_rows[col].append(ws.g, row);
    }

    fn recordRowFarkasInfeasible(ws: *WorkState, f_work: []const f64) !void {
        // After integer/binary bound rounding on a MILP, an activity contradiction may be
        // integer-only (LP relaxation still feasible): never emit an LP-invalid Farkas vector.
        if (ws.is_milp and ws.used_int_rounding) {
            if (ws.infeas_farkas) |old| ws.g.free(old);
            ws.infeas_farkas = null;
            ws.infeas_kind = .integer_only;
            ws.infeasible = true;
            ws.stats.infeasible_detected += 1;
            return;
        }
        const g = ws.g;
        const f = try g.dupe(f64, f_work);
        errdefer g.free(f);
        const s_sums = try g.alloc(cert.Sum, ws.n);
        defer g.free(s_sums);
        @memset(s_sums, .{});
        for (0..ws.m) |i| {
            if (!ws.rows[i].active or f[i] == 0.0) continue;
            for (ws.rows[i].terms.items) |t| {
                s_sums[t.col].add(rToF64(t.coeff), f[i]);
            }
        }
        const s_col = try g.alloc(f64, ws.n);
        defer g.free(s_col);
        for (s_col, s_sums) |*dst, s| {
            dst.* = canonZero(s.value() orelse return error.NumericOverflow);
        }
        try unwindFarkasSteps(g, ws.steps.items, f, s_col);
        if (ws.infeas_farkas) |old| g.free(old);
        ws.infeas_farkas = f;
        ws.infeas_kind = .row_farkas;
        ws.infeasible = true;
        ws.stats.infeasible_detected += 1;
    }

    fn computeRowActivity(ws: *const WorkState, row_idx: usize, skip_col: ?usize) !struct { min_act: Bound, max_act: Bound } {
        var min_act: Bound = .{ .finite = R.zero };
        var max_act: Bound = .{ .finite = R.zero };
        for (ws.rows[row_idx].terms.items) |t| {
            if (skip_col != null and t.col == skip_col.?) continue;
            const lo_b = if (t.coeff.num > 0) ws.var_lo[t.col] else ws.var_hi[t.col];
            const hi_b = if (t.coeff.num > 0) ws.var_hi[t.col] else ws.var_lo[t.col];
            const term_min = try boundMulR(lo_b, t.coeff);
            const term_max = try boundMulR(hi_b, t.coeff);
            min_act = try boundAdd(min_act, term_min);
            max_act = try boundAdd(max_act, term_max);
        }
        return .{ .min_act = min_act, .max_act = max_act };
    }

    fn checkDirectContradictions(ws: *WorkState) !bool {
        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            if (ws.var_kind[j] != .continuous) {
                const nlo = tightenIntBound(ws.var_lo[j], ws.var_kind[j], true) catch |err| switch (err) {
                    error.Overflow => {
                        ws.stats.overflow_skips += 1;
                        continue;
                    },
                    else => return err,
                };
                const nhi = tightenIntBound(ws.var_hi[j], ws.var_kind[j], false) catch |err| switch (err) {
                    error.Overflow => {
                        ws.stats.overflow_skips += 1;
                        continue;
                    },
                    else => return err,
                };
                if ((boundCmp(nlo, nhi) catch .eq) == .gt) {
                    ws.infeasible = true;
                    ws.infeas_kind = if (ws.has_direct_var_contradiction) .direct_var_bound else .integer_only;
                    ws.stats.infeasible_detected += 1;
                    return true;
                }
                const exact_ok = blk_ex: {
                    _ = nlo.toF64Exact() catch break :blk_ex false;
                    _ = nhi.toF64Exact() catch break :blk_ex false;
                    break :blk_ex true;
                };
                if (exact_ok) {
                    if ((boundCmp(nlo, ws.var_lo[j]) catch .eq) != .eq or (boundCmp(nhi, ws.var_hi[j]) catch .eq) != .eq) {
                        ws.used_int_rounding = true;
                    }
                    ws.var_lo[j] = nlo;
                    ws.var_hi[j] = nhi;
                }
            } else if ((boundCmp(ws.var_lo[j], ws.var_hi[j]) catch .eq) == .gt) {
                ws.infeasible = true;
                ws.infeas_kind = .direct_var_bound;
                ws.stats.infeasible_detected += 1;
                return true;
            }
        }
        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            if ((boundCmp(ws.rows[i].lo, ws.rows[i].hi) catch .eq) == .gt) {
                ws.infeasible = true;
                ws.infeas_kind = .direct_row_bound;
                ws.stats.infeasible_detected += 1;
                return true;
            }
        }
        return false;
    }

    fn eliminateFixedVar(ws: *WorkState, col: usize, is_dual_fixed: bool, at_lower: bool) !bool {
        const g = ws.g;
        const val = if (is_dual_fixed)
            (if (at_lower) ws.var_lo[col].finite else ws.var_hi[col].finite)
        else
            ws.var_lo[col].finite;

        if (ws.var_kind[col] == .binary and (val.den != 1 or val.num < 0 or val.num > 1)) return false;
        if (ws.var_kind[col] == .integer and val.den != 1) return false;

        _ = val.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return false;
        };
        const c_val = ws.var_cost[col].mul(val) catch {
            ws.stats.overflow_skips += 1;
            return false;
        };
        const new_offset = ws.offset.add(c_val) catch {
            ws.stats.overflow_skips += 1;
            return false;
        };
        _ = new_offset.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return false;
        };

        const row_list = ws.col_rows[col].items;
        const new_los = try g.alloc(Bound, row_list.len);
        defer g.free(new_los);
        const new_his = try g.alloc(Bound, row_list.len);
        defer g.free(new_his);
        var entries = try g.alloc(ColEntry, row_list.len);
        var entries_owned = true;
        defer if (entries_owned) g.free(entries);

        var cnt: usize = 0;
        for (row_list) |r| {
            if (!ws.rows[r].active) continue;
            const pos = ws.rows[r].findTerm(col) orelse continue;
            const a_rc = ws.rows[r].terms.items[pos].coeff;
            const shift = a_rc.mul(val) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            const nlo = boundSubR(ws.rows[r].lo, shift) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            const nhi = boundSubR(ws.rows[r].hi, shift) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            _ = nlo.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return false;
            };
            _ = nhi.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return false;
            };
            entries[cnt] = .{ .row = r, .coeff = a_rc };
            new_los[cnt] = nlo;
            new_his[cnt] = nhi;
            cnt += 1;
        }

        entries = try g.realloc(entries, cnt);

        try ws.steps.ensureUnusedCapacity(g, 1);

        ws.offset = new_offset;
        for (0..cnt) |k| {
            const r = entries[k].row;
            ws.rows[r].lo = new_los[k];
            ws.rows[r].hi = new_his[k];
            _ = ws.rows[r].removeCol(col);
        }
        ws.col_rows[col].clearRetainingCapacity();
        ws.var_active[col] = false;

        if (is_dual_fixed) {
            ws.steps.appendAssumeCapacity(.{ .dual_fixed_var = .{
                .col = col,
                .val = val,
                .at_lower = at_lower,
                .old_lo = ws.var_lo[col],
                .old_hi = ws.var_hi[col],
                .cost = ws.var_cost[col],
                .entries = entries,
            } });
        } else {
            ws.steps.appendAssumeCapacity(.{ .fixed_var = .{
                .col = col,
                .val = val,
                .cost = ws.var_cost[col],
                .entries = entries,
            } });
            ws.stats.fixed_vars += 1;
        }
        entries_owned = false;
        ws.stats.eliminated_vars += 1;
        return true;
    }

    fn passEmptyAndFixed(ws: *WorkState) !bool {
        var changed = false;

        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            if (ws.rows[i].terms.items.len != 0) continue;
            const lo_gt_0 = (boundCmp(ws.rows[i].lo, .{ .finite = R.zero }) catch .eq) == .gt;
            const hi_lt_0 = (boundCmp(ws.rows[i].hi, .{ .finite = R.zero }) catch .eq) == .lt;
            if (lo_gt_0 or hi_lt_0) {
                const f = try ws.g.alloc(f64, ws.m);
                defer ws.g.free(f);
                @memset(f, 0.0);
                f[i] = if (hi_lt_0) 1.0 else -1.0;
                try ws.recordRowFarkasInfeasible(f);
                return true;
            }
            try ws.steps.append(ws.g, .{ .empty_row = .{ .row = i } });
            ws.rows[i].active = false;
            ws.stats.empty_rows += 1;
            ws.stats.eliminated_rows += 1;
            changed = true;
        }

        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            if (ws.var_lo[j].isFinite() and ws.var_hi[j].isFinite()) {
                const ord = boundCmp(ws.var_lo[j], ws.var_hi[j]) catch {
                    ws.stats.overflow_skips += 1;
                    continue;
                };
                if (ord == .gt) {
                    ws.infeasible = true;
                    ws.infeas_kind = if (ws.is_milp) .integer_only else .direct_var_bound;
                    ws.stats.infeasible_detected += 1;
                    return true;
                }
                if (ord == .eq) {
                    if (try ws.eliminateFixedVar(j, false, true)) changed = true;
                }
            }
        }
        return changed;
    }

    fn passSingletonRows(ws: *WorkState) !bool {
        var changed = false;
        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            if (ws.rows[i].terms.items.len != 1) continue;

            const t = ws.rows[i].terms.items[0];
            const j = t.col;
            const a = t.coeff;
            const old_lo = ws.var_lo[j];
            const old_hi = ws.var_hi[j];

            const raw_lo = boundDivR(if (a.num > 0) ws.rows[i].lo else ws.rows[i].hi, a) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const raw_hi = boundDivR(if (a.num > 0) ws.rows[i].hi else ws.rows[i].lo, a) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };

            const imp_lo = tightenIntBound(raw_lo, ws.var_kind[j], true) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const imp_hi = tightenIntBound(raw_hi, ws.var_kind[j], false) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };

            const new_lo = boundMax(old_lo, imp_lo) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const new_hi = boundMin(old_hi, imp_hi) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };

            const contra = (boundCmp(new_lo, new_hi) catch {
                ws.stats.overflow_skips += 1;
                continue;
            }) == .gt;

            if (contra) {
                const raw_new_lo = boundMax(old_lo, raw_lo) catch .neg_inf;
                const raw_new_hi = boundMin(old_hi, raw_hi) catch .pos_inf;
                const lp_contra = (boundCmp(raw_new_lo, raw_new_hi) catch .eq) == .gt;
                if (lp_contra) {
                    const f = try ws.g.alloc(f64, ws.m);
                    defer ws.g.free(f);
                    @memset(f, 0.0);
                    if ((boundCmp(raw_lo, old_hi) catch .eq) == .gt) {
                        f[i] = if (a.num > 0) -1.0 else 1.0;
                        try ws.recordRowFarkasInfeasible(f);
                    } else if ((boundCmp(raw_hi, old_lo) catch .eq) == .lt) {
                        f[i] = if (a.num > 0) 1.0 else -1.0;
                        try ws.recordRowFarkasInfeasible(f);
                    } else {
                        ws.infeasible = true;
                        ws.infeas_kind = .direct_row_bound;
                        ws.stats.infeasible_detected += 1;
                    }
                } else {
                    ws.infeasible = true;
                    ws.infeas_kind = .integer_only;
                    ws.stats.infeasible_detected += 1;
                }
                return true;
            }

            _ = new_lo.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                continue;
            };
            _ = new_hi.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                continue;
            };

            const lo_tight = (boundCmp(imp_lo, old_lo) catch .eq) == .gt;
            const hi_tight = (boundCmp(imp_hi, old_hi) catch .eq) == .lt;

            try ws.steps.append(ws.g, .{ .singleton_row = .{
                .row = i,
                .col = j,
                .coeff = a,
                .old_lo = old_lo,
                .old_hi = old_hi,
                .new_lo = new_lo,
                .new_hi = new_hi,
                .row_lo = ws.rows[i].lo,
                .row_hi = ws.rows[i].hi,
                .lo_tightened = lo_tight,
                .hi_tightened = hi_tight,
            } });

            if (ws.var_kind[j] != .continuous and
                ((boundCmp(imp_lo, raw_lo) catch .eq) != .eq or (boundCmp(imp_hi, raw_hi) catch .eq) != .eq))
            {
                ws.used_int_rounding = true;
            }
            ws.var_lo[j] = new_lo;
            ws.var_hi[j] = new_hi;
            ws.rows[i].active = false;
            ws.rows[i].terms.clearRetainingCapacity();
            ws.removeRowFromCol(j, i);
            ws.stats.singleton_rows += 1;
            ws.stats.eliminated_rows += 1;
            changed = true;
        }
        return changed;
    }

    fn passForcingAndRedundantRows(ws: *WorkState) !bool {
        const g = ws.g;
        var changed = false;
        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            const terms = ws.rows[i].terms.items;
            if (terms.len == 0) continue;

            const act = ws.computeRowActivity(i, null) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const row_lo = ws.rows[i].lo;
            const row_hi = ws.rows[i].hi;

            const min_gt_hi = (boundCmp(act.min_act, row_hi) catch .eq) == .gt;
            const max_lt_lo = (boundCmp(act.max_act, row_lo) catch .eq) == .lt;
            if (min_gt_hi or max_lt_lo) {
                const f = try g.alloc(f64, ws.m);
                defer g.free(f);
                @memset(f, 0.0);
                f[i] = if (min_gt_hi) 1.0 else -1.0;
                try ws.recordRowFarkasInfeasible(f);
                return true;
            }

            const ge_lo = (boundCmp(act.min_act, row_lo) catch .lt) != .lt;
            const le_hi = (boundCmp(act.max_act, row_hi) catch .gt) != .gt;
            if (ge_lo and le_hi) {
                try ws.steps.append(g, .{ .redundant_row = .{ .row = i } });
                for (terms) |t| ws.removeRowFromCol(t.col, i);
                ws.rows[i].terms.clearRetainingCapacity();
                ws.rows[i].active = false;
                ws.stats.redundant_rows += 1;
                ws.stats.eliminated_rows += 1;
                changed = true;
                continue;
            }

            const force_upper = act.min_act.isFinite() and row_hi.isFinite() and ((boundCmp(act.min_act, row_hi) catch .lt) == .eq);
            const force_lower = !force_upper and act.max_act.isFinite() and row_lo.isFinite() and ((boundCmp(act.max_act, row_lo) catch .gt) == .eq);
            if (!force_upper and !force_lower) continue;

            if (try ws.applyForcingRow(i, force_upper)) {
                changed = true;
            }
        }
        return changed;
    }

    fn applyForcingRow(ws: *WorkState, row_idx: usize, force_upper: bool) !bool {
        const g = ws.g;
        const terms = ws.rows[row_idx].terms.items;
        const k_vars = terms.len;
        if (k_vars == 0) return false;

        var new_offset = ws.offset;
        const forced_vals = try g.alloc(R, k_vars);
        defer g.free(forced_vals);
        const forced_at_lo = try g.alloc(bool, k_vars);
        defer g.free(forced_at_lo);

        for (terms, 0..) |t, k| {
            const at_lo = if (force_upper) (t.coeff.num > 0) else (t.coeff.num < 0);
            const bnd = if (at_lo) ws.var_lo[t.col] else ws.var_hi[t.col];
            if (!bnd.isFinite()) return false;
            const val = bnd.finite;
            if (ws.var_kind[t.col] != .continuous and val.den != 1) return false;
            _ = val.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return false;
            };
            const term_c = ws.var_cost[t.col].mul(val) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            new_offset = new_offset.add(term_c) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            forced_vals[k] = val;
            forced_at_lo[k] = at_lo;
        }
        _ = new_offset.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return false;
        };

        var row_shifts = std.AutoHashMap(usize, R).init(g);
        defer row_shifts.deinit();

        for (terms, 0..) |t, k| {
            const val = forced_vals[k];
            for (ws.col_rows[t.col].items) |r| {
                if (r == row_idx or !ws.rows[r].active) continue;
                const pos = ws.rows[r].findTerm(t.col) orelse continue;
                const delta = ws.rows[r].terms.items[pos].coeff.mul(val) catch {
                    ws.stats.overflow_skips += 1;
                    return false;
                };
                const entry = try row_shifts.getOrPut(r);
                if (entry.found_existing) {
                    entry.value_ptr.* = entry.value_ptr.add(delta) catch {
                        ws.stats.overflow_skips += 1;
                        return false;
                    };
                } else {
                    entry.value_ptr.* = delta;
                }
            }
        }

        var it = row_shifts.iterator();
        while (it.next()) |kv| {
            const r = kv.key_ptr.*;
            const sh = kv.value_ptr.*;
            const nlo = boundSubR(ws.rows[r].lo, sh) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            const nhi = boundSubR(ws.rows[r].hi, sh) catch {
                ws.stats.overflow_skips += 1;
                return false;
            };
            _ = nlo.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return false;
            };
            _ = nhi.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return false;
            };
        }

        const vars_info = try g.alloc(ForcedVarInfo, k_vars);
        var built: usize = 0;
        var vi_owned = true;
        errdefer if (vi_owned) {
            for (vars_info[0..built]) |fv| g.free(fv.col_entries);
            g.free(vars_info);
        };

        for (terms, 0..) |t, k| {
            const j = t.col;
            var cnt: usize = 0;
            for (ws.col_rows[j].items) |r| {
                if (r != row_idx and ws.rows[r].active and ws.rows[r].findTerm(j) != null) cnt += 1;
            }
            const col_entries = try g.alloc(ColEntry, cnt);
            var idx: usize = 0;
            for (ws.col_rows[j].items) |r| {
                if (r != row_idx and ws.rows[r].active) {
                    if (ws.rows[r].findTerm(j)) |pos| {
                        col_entries[idx] = .{ .row = r, .coeff = ws.rows[r].terms.items[pos].coeff };
                        idx += 1;
                    }
                }
            }
            const was_fixed = ws.var_lo[j].isFinite() and ws.var_hi[j].isFinite() and
                ((boundCmp(ws.var_lo[j], ws.var_hi[j]) catch .lt) == .eq);
            vars_info[k] = .{
                .col = j,
                .coeff = t.coeff,
                .val = forced_vals[k],
                .at_lower = forced_at_lo[k],
                .was_fixed = was_fixed,
                .old_lo = ws.var_lo[j],
                .old_hi = ws.var_hi[j],
                .cost = ws.var_cost[j],
                .col_entries = col_entries,
            };
            built = k + 1;
        }

        const is_eq = ws.rows[row_idx].lo.isFinite() and ws.rows[row_idx].hi.isFinite() and
            ((boundCmp(ws.rows[row_idx].lo, ws.rows[row_idx].hi) catch .lt) == .eq);

        try ws.steps.ensureUnusedCapacity(g, 1);

        ws.offset = new_offset;
        var it2 = row_shifts.iterator();
        while (it2.next()) |kv| {
            const r = kv.key_ptr.*;
            const sh = kv.value_ptr.*;
            ws.rows[r].lo = boundSubR(ws.rows[r].lo, sh) catch unreachable;
            ws.rows[r].hi = boundSubR(ws.rows[r].hi, sh) catch unreachable;
        }
        for (vars_info) |fv| {
            for (fv.col_entries) |e| {
                _ = ws.rows[e.row].removeCol(fv.col);
            }
            ws.col_rows[fv.col].clearRetainingCapacity();
            ws.var_active[fv.col] = false;
        }
        ws.rows[row_idx].terms.clearRetainingCapacity();
        ws.rows[row_idx].active = false;

        ws.steps.appendAssumeCapacity(.{ .forcing_row = .{
            .row = row_idx,
            .force_upper = force_upper,
            .is_equality = is_eq,
            .vars = vars_info,
        } });
        vi_owned = false;
        ws.stats.forcing_rows += 1;
        ws.stats.eliminated_rows += 1;
        ws.stats.eliminated_vars += k_vars;
        return true;
    }

    fn hashNormalizedRow(terms: []const RowTerm) !u64 {
        var h = std.hash.Wyhash.init(0x7072_6573_6f6c_7665);
        const len_u64: u64 = @intCast(terms.len);
        h.update(std.mem.asBytes(&len_u64));
        const a0 = terms[0].coeff;
        for (terms) |t| {
            const ratio = try t.coeff.div(a0);
            const col_u64: u64 = @intCast(t.col);
            h.update(std.mem.asBytes(&col_u64));
            h.update(std.mem.asBytes(&ratio.num));
            h.update(std.mem.asBytes(&ratio.den));
        }
        return h.final();
    }

    fn rowsAreParallel(t1: []const RowTerm, t2: []const RowTerm) !?R {
        if (t1.len != t2.len or t1.len < 2) return null;
        if (t1[0].col != t2[0].col) return null;
        const lam = try t2[0].coeff.div(t1[0].coeff);
        if (lam.isZero()) return null;
        for (t1[1..], t2[1..]) |e1, e2| {
            if (e1.col != e2.col) return null;
            const expected = try e1.coeff.mul(lam);
            if (!(try expected.eql(e2.coeff))) return null;
        }
        return lam;
    }

    fn passParallelRows(ws: *WorkState) !bool {
        const g = ws.g;
        const RowKey = struct { hash: u64, row: usize };
        var keys: std.ArrayList(RowKey) = .empty;
        defer keys.deinit(g);

        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            const terms = ws.rows[i].terms.items;
            if (terms.len < 2) continue;
            const h = hashNormalizedRow(terms) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            try keys.append(g, .{ .hash = h, .row = i });
        }
        if (keys.items.len < 2) return false;

        std.mem.sort(RowKey, keys.items, {}, struct {
            fn less(_: void, a: RowKey, b: RowKey) bool {
                if (a.hash != b.hash) return a.hash < b.hash;
                return a.row < b.row;
            }
        }.less);

        var changed = false;
        var start: usize = 0;
        while (start < keys.items.len) {
            var end = start + 1;
            while (end < keys.items.len and keys.items[end].hash == keys.items[start].hash) : (end += 1) {}
            if (end - start >= 2) {
                for (start..end) |a_idx| {
                    const row_a = keys.items[a_idx].row;
                    if (!ws.rows[row_a].active) continue;
                    for (a_idx + 1..end) |b_idx| {
                        const row_b = keys.items[b_idx].row;
                        if (!ws.rows[row_b].active) continue;

                        const lam_opt = rowsAreParallel(ws.rows[row_a].terms.items, ws.rows[row_b].terms.items) catch {
                            ws.stats.overflow_skips += 1;
                            continue;
                        };
                        const lam = lam_opt orelse continue;

                        var keep_r = row_a;
                        var drop_r = row_b;
                        var use_lam = lam;

                        for (0..2) |attempt| {
                            if (attempt == 1) {
                                keep_r = row_b;
                                drop_r = row_a;
                                use_lam = R.one.div(lam) catch {
                                    ws.stats.overflow_skips += 1;
                                    break;
                                };
                            }
                            const imp_lo = boundDivR(if (use_lam.num > 0) ws.rows[drop_r].lo else ws.rows[drop_r].hi, use_lam) catch {
                                ws.stats.overflow_skips += 1;
                                continue;
                            };
                            const imp_hi = boundDivR(if (use_lam.num > 0) ws.rows[drop_r].hi else ws.rows[drop_r].lo, use_lam) catch {
                                ws.stats.overflow_skips += 1;
                                continue;
                            };
                            const old_lo1 = ws.rows[keep_r].lo;
                            const old_hi1 = ws.rows[keep_r].hi;
                            const new_lo1 = boundMax(old_lo1, imp_lo) catch {
                                ws.stats.overflow_skips += 1;
                                continue;
                            };
                            const new_hi1 = boundMin(old_hi1, imp_hi) catch {
                                ws.stats.overflow_skips += 1;
                                continue;
                            };

                            if ((boundCmp(new_lo1, new_hi1) catch .eq) == .gt) {
                                const f = try g.alloc(f64, ws.m);
                                defer g.free(f);
                                @memset(f, 0.0);
                                const inv_lam = rToF64(R.one.div(use_lam) catch break);
                                if ((boundCmp(imp_lo, old_hi1) catch .eq) == .gt) {
                                    f[keep_r] = 1.0;
                                    f[drop_r] = -inv_lam;
                                    try ws.recordRowFarkasInfeasible(f);
                                } else if ((boundCmp(imp_hi, old_lo1) catch .eq) == .lt) {
                                    f[keep_r] = -1.0;
                                    f[drop_r] = inv_lam;
                                    try ws.recordRowFarkasInfeasible(f);
                                } else {
                                    ws.infeasible = true;
                                    ws.infeas_kind = .direct_row_bound;
                                    ws.stats.infeasible_detected += 1;
                                }
                                return true;
                            }

                            _ = new_lo1.toF64Exact() catch {
                                if (attempt == 1) ws.stats.inexact_skips += 1;
                                continue;
                            };
                            _ = new_hi1.toF64Exact() catch {
                                if (attempt == 1) ws.stats.inexact_skips += 1;
                                continue;
                            };

                            const lo_from_drop = (boundCmp(imp_lo, old_lo1) catch .eq) == .gt;
                            const hi_from_drop = (boundCmp(imp_hi, old_hi1) catch .eq) == .lt;

                            try ws.steps.append(g, .{ .parallel_row = .{
                                .keep_row = keep_r,
                                .drop_row = drop_r,
                                .lambda = use_lam,
                                .old_lo1 = old_lo1,
                                .old_hi1 = old_hi1,
                                .new_lo1 = new_lo1,
                                .new_hi1 = new_hi1,
                                .drop_lo = ws.rows[drop_r].lo,
                                .drop_hi = ws.rows[drop_r].hi,
                                .lo_from_drop = lo_from_drop,
                                .hi_from_drop = hi_from_drop,
                            } });

                            ws.rows[keep_r].lo = new_lo1;
                            ws.rows[keep_r].hi = new_hi1;
                            for (ws.rows[drop_r].terms.items) |t| ws.removeRowFromCol(t.col, drop_r);
                            ws.rows[drop_r].terms.clearRetainingCapacity();
                            ws.rows[drop_r].active = false;
                            ws.stats.parallel_rows += 1;
                            ws.stats.eliminated_rows += 1;
                            changed = true;
                            break;
                        }
                        if (!ws.rows[row_a].active) break;
                    }
                }
            }
            start = end;
        }
        return changed;
    }

    fn passDualColumnFixing(ws: *WorkState) !bool {
        var changed = false;
        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            var can_fix_lo = ws.var_lo[j].isFinite() and ws.var_cost[j].num >= 0;
            var can_fix_hi = ws.var_hi[j].isFinite() and ws.var_cost[j].num <= 0;
            if (!can_fix_lo and !can_fix_hi) continue;

            for (ws.col_rows[j].items) |r| {
                if (!ws.rows[r].active) continue;
                const pos = ws.rows[r].findTerm(j) orelse continue;
                const a = ws.rows[r].terms.items[pos].coeff;
                const has_lo = ws.rows[r].lo.isFinite();
                const has_hi = ws.rows[r].hi.isFinite();
                if (a.num > 0) {
                    if (has_lo) can_fix_lo = false;
                    if (has_hi) can_fix_hi = false;
                } else if (a.num < 0) {
                    if (has_hi) can_fix_lo = false;
                    if (has_lo) can_fix_hi = false;
                }
                if (!can_fix_lo and !can_fix_hi) break;
            }

            if (can_fix_lo) {
                if (ws.var_kind[j] != .continuous and ws.var_lo[j].finite.den != 1) continue;
                if (try ws.eliminateFixedVar(j, true, true)) {
                    ws.stats.dual_fixed_cols += 1;
                    changed = true;
                }
            } else if (can_fix_hi) {
                if (ws.var_kind[j] != .continuous and ws.var_hi[j].finite.den != 1) continue;
                if (try ws.eliminateFixedVar(j, true, false)) {
                    ws.stats.dual_fixed_cols += 1;
                    changed = true;
                }
            }
        }
        return changed;
    }

    fn buildSortedColEntries(ws: *const WorkState, g: Allocator, col: usize) ![]ColEntry {
        var list: std.ArrayList(ColEntry) = .empty;
        errdefer list.deinit(g);
        for (ws.col_rows[col].items) |r| {
            if (!ws.rows[r].active) continue;
            if (ws.rows[r].findTerm(col)) |pos| {
                try list.append(g, .{ .row = r, .coeff = ws.rows[r].terms.items[pos].coeff });
            }
        }
        std.mem.sort(ColEntry, list.items, {}, struct {
            fn less(_: void, a: ColEntry, b: ColEntry) bool {
                return a.row < b.row;
            }
        }.less);
        return list.toOwnedSlice(g);
    }

    fn hashNormalizedCol(entries: []const ColEntry) !u64 {
        var h = std.hash.Wyhash.init(0x636f_6c64_6f6d_696e);
        const len_u64: u64 = @intCast(entries.len);
        h.update(std.mem.asBytes(&len_u64));
        const a0 = entries[0].coeff;
        for (entries) |e| {
            const ratio = try e.coeff.div(a0);
            const row_u64: u64 = @intCast(e.row);
            h.update(std.mem.asBytes(&row_u64));
            h.update(std.mem.asBytes(&ratio.num));
            h.update(std.mem.asBytes(&ratio.den));
        }
        return h.final();
    }

    fn colsAreParallel(e1: []const ColEntry, e2: []const ColEntry) !?R {
        if (e1.len != e2.len or e1.len == 0) return null;
        if (e1[0].row != e2[0].row) return null;
        const lam = try e1[0].coeff.div(e2[0].coeff);
        if (lam.isZero()) return null;
        for (e1[1..], e2[1..]) |u, v| {
            if (u.row != v.row) return null;
            const exp = try v.coeff.mul(lam);
            if (!(try exp.eql(u.coeff))) return null;
        }
        return lam;
    }

    fn passDominatedColumns(ws: *WorkState) !bool {
        const g = ws.g;
        const ColSig = struct { hash: u64, col: usize, entries: []ColEntry };
        var sigs: std.ArrayList(ColSig) = .empty;
        defer {
            for (sigs.items) |s| g.free(s.entries);
            sigs.deinit(g);
        }

        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            if (ws.col_rows[j].items.len == 0) continue;
            try sigs.ensureUnusedCapacity(g, 1);
            const entries = try ws.buildSortedColEntries(g, j);
            if (entries.len == 0) {
                g.free(entries);
                continue;
            }
            const h = hashNormalizedCol(entries) catch {
                g.free(entries);
                ws.stats.overflow_skips += 1;
                continue;
            };
            sigs.appendAssumeCapacity(.{ .hash = h, .col = j, .entries = entries });
        }
        if (sigs.items.len < 2) return false;

        std.mem.sort(ColSig, sigs.items, {}, struct {
            fn less(_: void, a: ColSig, b: ColSig) bool {
                if (a.hash != b.hash) return a.hash < b.hash;
                return a.col < b.col;
            }
        }.less);

        var changed = false;
        var start: usize = 0;
        while (start < sigs.items.len) {
            var end = start + 1;
            while (end < sigs.items.len and sigs.items[end].hash == sigs.items[start].hash) : (end += 1) {}
            if (end - start >= 2) {
                for (start..end) |a_idx| {
                    const j = sigs.items[a_idx].col;
                    if (!ws.var_active[j]) continue;
                    for (start..end) |b_idx| {
                        if (a_idx == b_idx) continue;
                        const k = sigs.items[b_idx].col;
                        if (!ws.var_active[k]) continue;

                        const lam_opt = colsAreParallel(sigs.items[a_idx].entries, sigs.items[b_idx].entries) catch {
                            ws.stats.overflow_skips += 1;
                            continue;
                        };
                        const lam = lam_opt orelse continue;

                        // A binary variable has bounded MILP domain {0, 1} and can NEVER act as an
                        // unbounded dominator column k.
                        if (ws.var_kind[k] == .binary) continue;
                        if (ws.var_kind[j] != .continuous) {
                            if (ws.var_kind[k] == .continuous or lam.den != 1) continue;
                        } else if (ws.var_kind[k] != .continuous) {
                            continue;
                        }

                        const lam_ck = lam.mul(ws.var_cost[k]) catch {
                            ws.stats.overflow_skips += 1;
                            continue;
                        };
                        const cmp_c = rCmp(ws.var_cost[j], lam_ck) catch {
                            ws.stats.overflow_skips += 1;
                            continue;
                        };

                        var fix_lo = false;
                        var fix_hi = false;
                        if (lam.num > 0) {
                            if (cmp_c != .lt and ws.var_lo[j].isFinite() and ws.var_hi[k] == .pos_inf) {
                                fix_lo = true;
                            } else if (cmp_c != .gt and ws.var_hi[j].isFinite() and ws.var_lo[k] == .neg_inf) {
                                fix_hi = true;
                            }
                        } else {
                            if (cmp_c != .lt and ws.var_lo[j].isFinite() and ws.var_lo[k] == .neg_inf) {
                                fix_lo = true;
                            } else if (cmp_c != .gt and ws.var_hi[j].isFinite() and ws.var_hi[k] == .pos_inf) {
                                fix_hi = true;
                            }
                        }

                        if (fix_lo) {
                            if (ws.var_kind[j] != .continuous and ws.var_lo[j].finite.den != 1) continue;
                            if (ws.var_kind[j] == .binary and (ws.var_lo[j].finite.num < 0 or ws.var_lo[j].finite.num > 1)) continue;
                            if (try ws.eliminateFixedVar(j, true, true)) {
                                ws.stats.dominated_cols += 1;
                                changed = true;
                                break;
                            }
                        } else if (fix_hi) {
                            if (ws.var_kind[j] != .continuous and ws.var_hi[j].finite.den != 1) continue;
                            if (ws.var_kind[j] == .binary and (ws.var_hi[j].finite.num < 0 or ws.var_hi[j].finite.num > 1)) continue;
                            if (try ws.eliminateFixedVar(j, true, false)) {
                                ws.stats.dominated_cols += 1;
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            start = end;
        }
        return changed;
    }

    fn passImpliedFreeCols(ws: *WorkState) !bool {
        const g = ws.g;
        var changed = false;

        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            if (ws.var_kind[j] != .continuous) continue;

            var row_opt: ?usize = null;
            var deg: usize = 0;
            for (ws.col_rows[j].items) |r| {
                if (!ws.rows[r].active) continue;
                if (ws.rows[r].findTerm(j) != null) {
                    row_opt = r;
                    deg += 1;
                    if (deg > 1) break;
                }
            }
            if (deg != 1) continue;
            const i = row_opt.?;
            const terms = ws.rows[i].terms.items;
            if (terms.len < 2) continue;

            const pos = ws.rows[i].findTerm(j) orelse continue;
            const a_ij = terms[pos].coeff;
            const row_lo = ws.rows[i].lo;
            const row_hi = ws.rows[i].hi;

            const is_eq = row_lo.isFinite() and row_hi.isFinite() and ((boundCmp(row_lo, row_hi) catch .lt) == .eq);
            var active_is_upper = false;
            var rhs: R = R.zero;

            const other_act = ws.computeRowActivity(i, j) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };

            if (is_eq) {
                rhs = row_lo.finite;
                const num_lo = boundAdd(.{ .finite = rhs }, boundMulR(other_act.max_act, R{ .num = -1, .den = 1 }) catch continue) catch {
                    ws.stats.overflow_skips += 1;
                    continue;
                };
                const num_hi = boundAdd(.{ .finite = rhs }, boundMulR(other_act.min_act, R{ .num = -1, .den = 1 }) catch continue) catch {
                    ws.stats.overflow_skips += 1;
                    continue;
                };
                const imp_lo = boundDivR(if (a_ij.num > 0) num_lo else num_hi, a_ij) catch {
                    ws.stats.overflow_skips += 1;
                    continue;
                };
                const imp_hi = boundDivR(if (a_ij.num > 0) num_hi else num_lo, a_ij) catch {
                    ws.stats.overflow_skips += 1;
                    continue;
                };
                const lo_ok = (boundCmp(ws.var_lo[j], imp_lo) catch .gt) != .gt;
                const hi_ok = (boundCmp(imp_hi, ws.var_hi[j]) catch .gt) != .gt;
                if (!lo_ok or !hi_ok) continue;
            } else {
                if (!row_lo.isFinite() and row_hi.isFinite()) {
                    active_is_upper = true;
                    rhs = row_hi.finite;
                    const num_bound = boundAdd(.{ .finite = rhs }, boundMulR(other_act.max_act, R{ .num = -1, .den = 1 }) catch continue) catch {
                        ws.stats.overflow_skips += 1;
                        continue;
                    };
                    if (a_ij.num > 0 and ws.var_cost[j].num <= 0 and ws.var_hi[j] == .pos_inf) {
                        const imp_lo = boundDivR(num_bound, a_ij) catch continue;
                        if ((boundCmp(ws.var_lo[j], imp_lo) catch .gt) == .gt) continue;
                    } else if (a_ij.num < 0 and ws.var_cost[j].num >= 0 and ws.var_lo[j] == .neg_inf) {
                        const imp_hi = boundDivR(num_bound, a_ij) catch continue;
                        if ((boundCmp(imp_hi, ws.var_hi[j]) catch .gt) == .gt) continue;
                    } else {
                        continue;
                    }
                } else if (row_lo.isFinite() and !row_hi.isFinite()) {
                    active_is_upper = false;
                    rhs = row_lo.finite;
                    const num_bound = boundAdd(.{ .finite = rhs }, boundMulR(other_act.min_act, R{ .num = -1, .den = 1 }) catch continue) catch {
                        ws.stats.overflow_skips += 1;
                        continue;
                    };
                    if (a_ij.num > 0 and ws.var_cost[j].num >= 0 and ws.var_lo[j] == .neg_inf) {
                        const imp_hi = boundDivR(num_bound, a_ij) catch continue;
                        if ((boundCmp(imp_hi, ws.var_hi[j]) catch .gt) == .gt) continue;
                    } else if (a_ij.num < 0 and ws.var_cost[j].num <= 0 and ws.var_hi[j] == .pos_inf) {
                        const imp_lo = boundDivR(num_bound, a_ij) catch continue;
                        if ((boundCmp(ws.var_lo[j], imp_lo) catch .gt) == .gt) continue;
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }

            const y_i = ws.var_cost[j].div(a_ij) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const off_delta = y_i.mul(rhs) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            const new_offset = ws.offset.add(off_delta) catch {
                ws.stats.overflow_skips += 1;
                continue;
            };
            _ = new_offset.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                continue;
            };

            const new_costs = try g.alloc(R, terms.len - 1);
            defer g.free(new_costs);
            const other_terms = try g.alloc(RowTerm, terms.len - 1);
            var ot_owned = true;
            errdefer if (ot_owned) g.free(other_terms);

            var ok = true;
            var k_idx: usize = 0;
            for (terms) |t| {
                if (t.col == j) continue;
                const d_c = y_i.mul(t.coeff) catch {
                    ws.stats.overflow_skips += 1;
                    ok = false;
                    break;
                };
                const nc = ws.var_cost[t.col].sub(d_c) catch {
                    ws.stats.overflow_skips += 1;
                    ok = false;
                    break;
                };
                _ = nc.toF64Exact() catch {
                    ws.stats.inexact_skips += 1;
                    ok = false;
                    break;
                };
                new_costs[k_idx] = nc;
                other_terms[k_idx] = t;
                k_idx += 1;
            }
            if (!ok) {
                g.free(other_terms);
                ot_owned = false;
                continue;
            }

            try ws.steps.ensureUnusedCapacity(g, 1);

            ws.offset = new_offset;
            for (other_terms, 0..) |t, idx| {
                ws.var_cost[t.col] = new_costs[idx];
                ws.removeRowFromCol(t.col, i);
            }
            ws.col_rows[j].clearRetainingCapacity();
            ws.var_active[j] = false;
            ws.rows[i].terms.clearRetainingCapacity();
            ws.rows[i].active = false;

            ws.steps.appendAssumeCapacity(.{ .implied_free_col = .{
                .row = i,
                .col = j,
                .coeff = a_ij,
                .cost = ws.var_cost[j],
                .rhs = rhs,
                .is_equality = is_eq,
                .active_is_upper = active_is_upper,
                .row_terms = other_terms,
            } });
            ot_owned = false;
            ws.stats.implied_free_cols += 1;
            ws.stats.eliminated_vars += 1;
            ws.stats.eliminated_rows += 1;
            changed = true;
        }
        return changed;
    }

    fn trySubstituteDoubleton(
        ws: *WorkState,
        row_idx: usize,
        j1: usize,
        a1: R,
        j2: usize,
        a2: R,
        rhs: R,
        max_col_deg: usize,
    ) !enum { skipped, substituted, infeasible } {
        const g = ws.g;

        var deg1: usize = 0;
        for (ws.col_rows[j1].items) |r| {
            if (r != row_idx and ws.rows[r].active and ws.rows[r].findTerm(j1) != null) deg1 += 1;
        }
        if (deg1 > max_col_deg) return .skipped;

        const neg_a2 = a2.neg() catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const alpha = neg_a2.div(a1) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const beta = rhs.div(a1) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };

        if (ws.var_kind[j1] != .continuous) {
            if (ws.var_kind[j2] == .continuous or alpha.den != 1 or beta.den != 1) return .skipped;
        }

        const l1_sub = boundSubR(ws.var_lo[j1], beta) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const u1_sub = boundSubR(ws.var_hi[j1], beta) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const raw_imp_lo2 = boundDivR(if (alpha.num > 0) l1_sub else u1_sub, alpha) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const raw_imp_hi2 = boundDivR(if (alpha.num > 0) u1_sub else l1_sub, alpha) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const imp_lo2 = tightenIntBound(raw_imp_lo2, ws.var_kind[j2], true) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const imp_hi2 = tightenIntBound(raw_imp_hi2, ws.var_kind[j2], false) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };

        const old_lo2 = ws.var_lo[j2];
        const old_hi2 = ws.var_hi[j2];
        const new_lo2 = boundMax(old_lo2, imp_lo2) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const new_hi2 = boundMin(old_hi2, imp_hi2) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };

        if ((boundCmp(new_lo2, new_hi2) catch .eq) == .gt) {
            const raw_new_lo2 = boundMax(old_lo2, raw_imp_lo2) catch .neg_inf;
            const raw_new_hi2 = boundMin(old_hi2, raw_imp_hi2) catch .pos_inf;
            if ((boundCmp(raw_new_lo2, raw_new_hi2) catch .eq) == .gt) {
                const f = try g.alloc(f64, ws.m);
                defer g.free(f);
                @memset(f, 0.0);
                if ((boundCmp(raw_imp_lo2, old_hi2) catch .eq) == .gt) {
                    f[row_idx] = if (a2.num > 0) -1.0 else 1.0;
                    try ws.recordRowFarkasInfeasible(f);
                } else if ((boundCmp(raw_imp_hi2, old_lo2) catch .eq) == .lt) {
                    f[row_idx] = if (a2.num > 0) 1.0 else -1.0;
                    try ws.recordRowFarkasInfeasible(f);
                } else {
                    ws.infeasible = true;
                    ws.infeas_kind = .direct_var_bound;
                    ws.stats.infeasible_detected += 1;
                }
            } else {
                ws.infeasible = true;
                ws.infeas_kind = .integer_only;
                ws.stats.infeasible_detected += 1;
            }
            return .infeasible;
        }

        _ = new_lo2.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return .skipped;
        };
        _ = new_hi2.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return .skipped;
        };
        const c1 = ws.var_cost[j1];
        const new_c2 = (ws.var_cost[j2].add(alpha.mul(c1) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        })) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        const new_offset = (ws.offset.add(beta.mul(c1) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        })) catch {
            ws.stats.overflow_skips += 1;
            return .skipped;
        };
        _ = new_c2.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return .skipped;
        };
        _ = new_offset.toF64Exact() catch {
            ws.stats.inexact_skips += 1;
            return .skipped;
        };

        const RowUpdate = struct { row: usize, a_k1: R, new_a_k2: R, new_lo: Bound, new_hi: Bound };
        const updates = try g.alloc(RowUpdate, deg1);
        defer g.free(updates);

        var u_cnt: usize = 0;
        for (ws.col_rows[j1].items) |r| {
            if (r == row_idx or !ws.rows[r].active) continue;
            const pos1 = ws.rows[r].findTerm(j1) orelse continue;
            const a_k1 = ws.rows[r].terms.items[pos1].coeff;
            const old_a_k2: R = if (ws.rows[r].findTerm(j2)) |pos2| ws.rows[r].terms.items[pos2].coeff else R.zero;
            const new_a_k2 = (old_a_k2.add(alpha.mul(a_k1) catch {
                ws.stats.overflow_skips += 1;
                return .skipped;
            })) catch {
                ws.stats.overflow_skips += 1;
                return .skipped;
            };
            const shift = beta.mul(a_k1) catch {
                ws.stats.overflow_skips += 1;
                return .skipped;
            };
            const nlo = boundSubR(ws.rows[r].lo, shift) catch {
                ws.stats.overflow_skips += 1;
                return .skipped;
            };
            const nhi = boundSubR(ws.rows[r].hi, shift) catch {
                ws.stats.overflow_skips += 1;
                return .skipped;
            };
            _ = new_a_k2.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return .skipped;
            };
            _ = nlo.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return .skipped;
            };
            _ = nhi.toF64Exact() catch {
                ws.stats.inexact_skips += 1;
                return .skipped;
            };
            updates[u_cnt] = .{ .row = r, .a_k1 = a_k1, .new_a_k2 = new_a_k2, .new_lo = nlo, .new_hi = nhi };
            u_cnt += 1;
        }

        const col1_entries = try g.alloc(ColEntry, u_cnt);
        var c1e_owned = true;
        errdefer if (c1e_owned) g.free(col1_entries);
        for (updates[0..u_cnt], 0..) |u, k| {
            col1_entries[k] = .{ .row = u.row, .coeff = u.a_k1 };
        }
        try ws.steps.ensureUnusedCapacity(g, 1);
        try ws.col_rows[j2].ensureUnusedCapacity(g, u_cnt);
        for (updates[0..u_cnt]) |u| {
            try ws.rows[u.row].terms.ensureUnusedCapacity(g, 1);
        }

        const lo2_from_elim = (boundCmp(imp_lo2, old_lo2) catch .eq) == .gt;
        const hi2_from_elim = (boundCmp(imp_hi2, old_hi2) catch .eq) == .lt;

        if (ws.var_kind[j2] != .continuous and
            ((boundCmp(imp_lo2, raw_imp_lo2) catch .eq) != .eq or (boundCmp(imp_hi2, raw_imp_hi2) catch .eq) != .eq))
        {
            ws.used_int_rounding = true;
        }
        ws.offset = new_offset;
        ws.var_cost[j2] = new_c2;
        ws.var_lo[j2] = new_lo2;
        ws.var_hi[j2] = new_hi2;

        for (updates[0..u_cnt]) |u| {
            ws.rows[u.row].lo = u.new_lo;
            ws.rows[u.row].hi = u.new_hi;
            _ = ws.rows[u.row].removeCol(j1);
            ws.rows[u.row].setOrAddCol(g, j2, u.new_a_k2) catch unreachable;
            if (u.new_a_k2.isZero()) {
                ws.removeRowFromCol(j2, u.row);
            } else {
                ws.addRowToColIfMissing(j2, u.row) catch unreachable;
            }
        }

        ws.removeRowFromCol(j2, row_idx);
        ws.col_rows[j1].clearRetainingCapacity();
        ws.var_active[j1] = false;
        ws.rows[row_idx].terms.clearRetainingCapacity();
        ws.rows[row_idx].active = false;

        ws.steps.appendAssumeCapacity(.{ .doubleton_eq = .{
            .row = row_idx,
            .elim_var = j1,
            .keep_var = j2,
            .a1 = a1,
            .a2 = a2,
            .rhs = rhs,
            .alpha = alpha,
            .beta = beta,
            .old_c1 = c1,
            .old_lo1 = ws.var_lo[j1],
            .old_hi1 = ws.var_hi[j1],
            .old_lo2 = old_lo2,
            .old_hi2 = old_hi2,
            .new_lo2 = new_lo2,
            .new_hi2 = new_hi2,
            .lo2_from_elim = lo2_from_elim,
            .hi2_from_elim = hi2_from_elim,
            .col1_entries = col1_entries,
        } });
        c1e_owned = false;
        ws.stats.doubleton_substitutions += 1;
        ws.stats.eliminated_vars += 1;
        ws.stats.eliminated_rows += 1;
        return .substituted;
    }

    fn passDoubletonEqualities(ws: *WorkState, max_col_deg: usize) !bool {
        var changed = false;
        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            if (ws.rows[i].terms.items.len != 2) continue;
            if (!ws.rows[i].lo.isFinite() or !ws.rows[i].hi.isFinite()) continue;
            if ((boundCmp(ws.rows[i].lo, ws.rows[i].hi) catch .lt) != .eq) continue;

            const t0 = ws.rows[i].terms.items[0];
            const t1 = ws.rows[i].terms.items[1];
            const rhs = ws.rows[i].lo.finite;

            const d0 = ws.col_rows[t0.col].items.len;
            const d1 = ws.col_rows[t1.col].items.len;
            const first = if (d0 <= d1) t0 else t1;
            const second = if (d0 <= d1) t1 else t0;

            switch (try ws.trySubstituteDoubleton(i, first.col, first.coeff, second.col, second.coeff, rhs, max_col_deg)) {
                .infeasible => return true,
                .substituted => {
                    changed = true;
                    continue;
                },
                .skipped => {},
            }
            switch (try ws.trySubstituteDoubleton(i, second.col, second.coeff, first.col, first.coeff, rhs, max_col_deg)) {
                .infeasible => return true,
                .substituted => changed = true,
                .skipped => {},
            }
        }
        return changed;
    }

    fn buildReducedModel(ws: *const WorkState, g: Allocator, src: *const model.Model) !struct {
        reduced: model.Model,
        var_map: []?usize,
        row_map: []?usize,
    } {
        var red = model.Model.init(g);
        var red_owned = true;
        errdefer if (red_owned) red.deinit();

        red.objective_sense = src.objective_sense;
        red.objective_offset = canonZero(try ws.offset.toF64Exact());

        const var_map = try g.alloc(?usize, ws.n);
        var vm_owned = true;
        errdefer if (vm_owned) g.free(var_map);
        @memset(var_map, null);

        for (0..ws.n) |j| {
            if (!ws.var_active[j]) continue;
            const lo_f = canonZero(try ws.var_lo[j].toF64Exact());
            const hi_f = canonZero(try ws.var_hi[j].toF64Exact());
            const c_f = canonZero(try ws.var_cost[j].toF64Exact());
            const jr = try red.addVar(lo_f, hi_f, c_f);
            red.variables.items[jr].kind = ws.var_kind[j];
            var_map[j] = jr;
        }

        const row_map = try g.alloc(?usize, ws.m);
        var rm_owned = true;
        errdefer if (rm_owned) g.free(row_map);
        @memset(row_map, null);

        var terms_buf: std.ArrayList(model.Term) = .empty;
        defer terms_buf.deinit(g);

        for (0..ws.m) |i| {
            if (!ws.rows[i].active) continue;
            terms_buf.clearRetainingCapacity();
            for (ws.rows[i].terms.items) |t| {
                const jr = var_map[t.col] orelse return error.InvalidModelState;
                const cf = canonZero(try t.coeff.toF64Exact());
                try terms_buf.append(g, .{ .variable = jr, .coefficient = cf });
            }
            const lo_f = canonZero(try ws.rows[i].lo.toF64Exact());
            const hi_f = canonZero(try ws.rows[i].hi.toF64Exact());
            const ir = try red.addConstraint(terms_buf.items, lo_f, hi_f);
            row_map[i] = ir;
        }

        red_owned = false;
        vm_owned = false;
        rm_owned = false;
        return .{ .reduced = red, .var_map = var_map, .row_map = row_map };
    }
};

// Borrowed source ownership transfers only after this no-op result is built.
// Both budget stops and unsupported dyadics use the same identity maps.
fn unchangedResult(g: Allocator, source: model.Model, stats: Stats) !Result {
    var reduced = try source.clone(g);
    errdefer reduced.deinit();
    const var_map = try g.alloc(?usize, source.variables.items.len);
    errdefer g.free(var_map);
    for (var_map, 0..) |*dst, j| dst.* = j;
    const row_map = try g.alloc(?usize, source.constraints.items.len);
    errdefer g.free(row_map);
    for (row_map, 0..) |*dst, i| dst.* = i;
    const steps = try g.alloc(Step, 0);
    return .{
        .allocator = g,
        .source = source,
        .reduced = reduced,
        .status = .unchanged,
        .var_map = var_map,
        .row_map = row_map,
        .steps = steps,
        .stats = stats,
    };
}

/// Runs certified exact-rational LP/MILP presolve on `m` without mutating `m`.
/// Rejects nonlinear/conic models (`error.NotLinear`) and transient `Clock.now` source
/// mutations (`error.SourceMutated`).
pub fn presolve(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats_out: ?*Stats,
) !Result {
    @setFloatMode(.strict);
    var local_stats = Stats{ .attempted = 1 };
    if (GuardedClock.upstreamMutated(options.clock)) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.SourceMutated;
    }

    validateLinearModel(m) catch |err| {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return err;
    };

    var src_snap = try m.clone(g);
    var src_owned = true;
    errdefer if (src_owned) src_snap.deinit();

    var guard = ClockGuard{
        .original = m,
        .snapshot = &src_snap,
        .clock = options.clock,
    };
    const start = guard.now();
    if (!guard.check()) {
        local_stats.rejected_source += 1;
        local_stats.presolve_ns = guard.elapsed(start);
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.SourceMutated;
    }

    if (GuardedClock.upstreamExpired(guard.clock)) {
        local_stats.stopped_budget += 1;
        var result = try unchangedResult(g, src_snap, local_stats);
        src_owned = false;
        errdefer result.deinit();
        if (!guard.check()) {
            local_stats.rejected_source += 1;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return error.SourceMutated;
        }
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return result;
    }

    var ws = WorkState.init(g, &src_snap, options.relax_integrality, &local_stats) catch |err| switch (err) {
        error.UnrepresentableModel => {
            var result = try unchangedResult(g, src_snap, local_stats);
            src_owned = false;
            errdefer result.deinit();
            local_stats.presolve_ns = guard.elapsed(start);
            if (!guard.check()) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.SourceMutated;
            }
            if (GuardedClock.upstreamExpired(guard.clock)) local_stats.stopped_budget += 1;
            result.stats = local_stats;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return result;
        },
        else => return err,
    };
    defer ws.deinit();

    if (GuardedClock.upstreamExpired(guard.clock)) {
        local_stats.stopped_budget += 1;
    } else if (!(try ws.checkDirectContradictions())) {
        var round: usize = 0;
        while (round < options.max_rounds) : (round += 1) {
            if (!guard.check()) {
                local_stats.rejected_source += 1;
                local_stats.presolve_ns = guard.elapsed(start);
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.SourceMutated;
            }
            if (guard.budgetExceeded(start, options.max_time_ns)) {
                local_stats.stopped_budget += 1;
                break;
            }

            local_stats.rounds += 1;
            var changed = false;

            if (try ws.passEmptyAndFixed()) changed = true;
            if (ws.infeasible) break;

            if (options.enable_singleton_rows) {
                if (try ws.passSingletonRows()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_forcing_and_redundant_rows) {
                if (try ws.passForcingAndRedundantRows()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_parallel_rows) {
                if (try ws.passParallelRows()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_dual_column_fixing) {
                if (try ws.passDualColumnFixing()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_dominated_columns) {
                if (try ws.passDominatedColumns()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_implied_free) {
                if (try ws.passImpliedFreeCols()) changed = true;
                if (ws.infeasible) break;
            }

            if (options.enable_doubleton_eq) {
                if (try ws.passDoubletonEqualities(options.max_doubleton_col_degree)) changed = true;
                if (ws.infeasible) break;
            }

            if (!changed) break;
        }
    }

    local_stats.presolve_ns = guard.elapsed(start);
    if (!guard.check()) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.SourceMutated;
    }

    const built = try ws.buildReducedModel(g, &src_snap);
    var red = built.reduced;
    var red_owned = true;
    errdefer if (red_owned) red.deinit();
    const vm = built.var_map;
    var vm_owned = true;
    errdefer if (vm_owned) g.free(vm);
    const rm = built.row_map;
    var rm_owned = true;
    errdefer if (rm_owned) g.free(rm);

    const steps = try ws.steps.toOwnedSlice(g);
    var steps_owned = true;
    errdefer if (steps_owned) {
        for (steps) |*st| st.deinit(g);
        g.free(steps);
    };

    const infeas_farkas = ws.infeas_farkas;
    ws.infeas_farkas = null;

    const status: Status = if (ws.infeasible)
        .infeasible
    else if (steps.len > 0)
        .reduced
    else
        .unchanged;

    if (stats_out) |sp| mergeStats(sp, local_stats);

    src_owned = false;
    red_owned = false;
    vm_owned = false;
    rm_owned = false;
    steps_owned = false;

    return .{
        .allocator = g,
        .source = src_snap,
        .reduced = red,
        .status = status,
        .var_map = vm,
        .row_map = rm,
        .steps = steps,
        .infeas_kind = ws.infeas_kind,
        .infeas_farkas = infeas_farkas,
        .stats = local_stats,
    };
}
