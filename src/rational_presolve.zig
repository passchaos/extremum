//! Checked exact-rational feasibility-based bound tightening (FBBT) presolve
//! over linear source Models.
//!
//! Uses `rational_basis.Rational` (checked `i128` arithmetic):
//! - Integer and binary variables tighten strictly inward via exact rational
//!   `ceil(lo_Q)` / `floor(hi_Q)` (plus `[0, 1]` intersection for `.binary`),
//!   represented losslessly in binary64 (`toF64Exact`).
//! - Continuous variables tighten via outward binary64 rounding
//!   (`lo_Q.bounds().lower <= lo_Q`, `hi_Q.bounds().upper >= hi_Q`) so NO
//!   feasible point in `P` or `P_I` is EVER excluded!
//! - Checked `i128` overflow, unrepresentable dyadic/float endpoints, or time
//!   budgets stop propagation cleanly without corrupting any already-proved
//!   bound (`overflow_skips` / `stopped_budget`), while exact rational bound or
//!   row contradictions (`lo > hi`) certify infeasibility early.
//! - Snapshots `Model` before any `Clock.now` callback, verifies `matches`
//!   after the final callback (`error.SourceMutated`), and commits tightened
//!   bounds in `tightenInPlace` atomically with zero mutation on OOM or drift.
const std = @import("std");
const model = @import("model.zig");
const rb = @import("rational_basis.zig");
const rd = @import("rational_dual.zig");
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source mutations during observations are detected after the
/// final callback and fail closed with `error.SourceMutated`.
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const Options = struct {
    max_rounds: usize = 32,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Status = enum {
    unchanged,
    tightened,
    infeasible,
};

pub const ContradictionKind = enum {
    none,
    variable_bound,
    constraint_lower,
    constraint_upper,
    constraint_range,
};

pub const Stats = struct {
    attempted: usize = 0,
    rounds: usize = 0,
    tightened_bounds: usize = 0,
    tightened_integer: usize = 0,
    tightened_continuous: usize = 0,
    fixed_variables: usize = 0,
    infeasible_detected: usize = 0,
    farkas_certified: usize = 0,
    overflow_skips: usize = 0,
    stopped_budget: usize = 0,
    rejected_source: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    presolve_ns: u64 = 0,
};

pub const Result = struct {
    allocator: Allocator,
    source: model.Model,
    tightened: model.Model,
    status: Status,
    rounds: usize = 0,
    tightened_bounds: usize = 0,
    fixed_variables: usize = 0,
    overflow_skips: usize = 0,
    contradiction_kind: ContradictionKind = .none,
    contradiction_index: usize = 0,
    farkas: ?rd.FarkasCertificate = null,

    pub fn deinit(r: *Result) void {
        if (r.farkas) |*f| f.deinit();
        r.tightened.deinit();
        r.source.deinit();
        r.* = undefined;
    }

    pub fn matches(r: *const Result, m: *const model.Model) bool {
        return sameModel(&r.source, m);
    }

    /// Independent structural verification against live `m`:
    /// - `source` matches live `m` and is a valid linear model;
    /// - `tightened` preserves dimensions, objective sense/offset, variable
    ///   kinds/costs, and every constraint row identically;
    /// - for `.unchanged` / `.tightened`, every variable bound is consistent
    ///   (`lower <= upper`), monotone relative to `source`, integral for
    ///   `.integer`/`.binary` (and in `[0, 1]` for `.binary`), and if
    ///   `.unchanged`, identical to `source`;
    /// - if `farkas` is attached on `.infeasible`, replays `farkas.verify(&tightened)`.
    pub fn verify(r: *const Result, m: *const model.Model) !bool {
        if (!r.matches(m)) return false;
        validateLinearModel(m) catch return false;
        validateLinearModel(&r.tightened) catch return false;
        if (r.tightened.variables.items.len != m.variables.items.len or
            r.tightened.constraints.items.len != m.constraints.items.len or
            r.tightened.objective_offset != m.objective_offset or
            r.tightened.objective_sense != m.objective_sense)
        {
            return false;
        }
        for (m.constraints.items, r.tightened.constraints.items) |src_r, tgt_r| {
            if (src_r.lower != tgt_r.lower or src_r.upper != tgt_r.upper or src_r.terms.len != tgt_r.terms.len) return false;
            for (src_r.terms, tgt_r.terms) |u, v| {
                if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
            }
        }
        var any_changed = false;
        for (m.variables.items, r.tightened.variables.items) |src_v, tgt_v| {
            if (src_v.cost != tgt_v.cost or src_v.kind != tgt_v.kind) return false;
            if (tgt_v.lower < src_v.lower or tgt_v.upper > src_v.upper) return false;
            if (tgt_v.lower != src_v.lower or tgt_v.upper != src_v.upper) any_changed = true;
            if (r.status != .infeasible) {
                if (tgt_v.lower > tgt_v.upper) return false;
                if (tgt_v.kind != .continuous) {
                    if (std.math.isFinite(tgt_v.lower) and tgt_v.lower != @round(tgt_v.lower)) return false;
                    if (std.math.isFinite(tgt_v.upper) and tgt_v.upper != @round(tgt_v.upper)) return false;
                    if (tgt_v.kind == .binary and (tgt_v.lower < 0 or tgt_v.upper > 1)) return false;
                }
            }
        }
        switch (r.status) {
            .unchanged => {
                if (any_changed or r.contradiction_kind != .none or r.farkas != null) return false;
            },
            .tightened => {
                if (!any_changed or r.contradiction_kind != .none or r.farkas != null) return false;
            },
            .infeasible => {
                if (r.contradiction_kind == .none) return false;
                if (r.farkas) |*f| {
                    if (!try f.verify(&r.tightened)) return false;
                }
            },
        }
        return true;
    }
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    const subtraction = @subWithOverflow(stamp(o), start);
    if (subtraction[1] != 0) return 0;
    const d = subtraction[0];
    return if (d > 0) @intCast(@min(d, std.math.maxInt(u64))) else 0;
}

fn recordElapsed(stats: ?*Stats, options: Options, start: i128) void {
    const dt = elapsed(options, start);
    if (stats) |s| s.presolve_ns +|= dt;
}

fn magnitude(n: i128) !u128 {
    if (n == std.math.minInt(i128)) return error.Overflow;
    return @intCast(if (n < 0) -n else n);
}

fn bitWidth(n: u128) usize {
    return @intCast(128 - @clz(n));
}

fn noteRational(stats: ?*Stats, q: R) void {
    const s = stats orelse return;
    s.max_num_bits = @max(s.max_num_bits, bitWidth(magnitude(q.num) catch return));
    s.max_den_bits = @max(s.max_den_bits, bitWidth(@intCast(q.den)));
}

fn sameModel(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        a.objective_offset != b.objective_offset or
        a.objective_sense != b.objective_sense or
        a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or
        a.cones.items.len != 0 or b.cones.items.len != 0)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |x, y| {
        if (x.lower != y.lower or x.upper != y.upper or x.cost != y.cost or x.kind != y.kind) return false;
    }
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (x.lower != y.lower or x.upper != y.upper or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| {
            if (u.variable != v.variable or u.coefficient != v.coefficient) return false;
        }
    }
    return true;
}

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.NonFinite;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost)) return error.NonFinite;
        if (std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == model.inf or v.upper == -model.inf) return error.InvalidBounds;
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf) return error.InvalidBounds;
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

/// Exact rational ceiling `ceil(q.num / q.den)` as a reduced integer Rational.
pub fn ceilInt(q: R) !R {
    if (!q.valid()) return error.InvalidRational;
    const fl = @divFloor(q.num, q.den);
    const rem = @mod(q.num, q.den);
    if (rem == 0) return .{ .num = fl, .den = 1 };
    const inc = @addWithOverflow(fl, 1);
    if (inc[1] != 0 or inc[0] == std.math.minInt(i128)) return error.Overflow;
    return .{ .num = inc[0], .den = 1 };
}

/// Exact rational floor `floor(q.num / q.den)` as a reduced integer Rational.
pub fn floorInt(q: R) !R {
    if (!q.valid()) return error.InvalidRational;
    const fl = @divFloor(q.num, q.den);
    if (fl == std.math.minInt(i128)) return error.Overflow;
    return .{ .num = fl, .den = 1 };
}

/// Exact rational `a <= b` (`(a - b).num <= 0` when checked subtraction succeeds,
/// or cross-multiplied in `i256` without any loss of exactness).
fn rationalLess(a: R, b: R) bool {
    const lhs: i256 = @as(i256, a.num) * @as(i256, b.den);
    const rhs: i256 = @as(i256, b.num) * @as(i256, a.den);
    return lhs < rhs;
}

const ExtBound = struct {
    finite: bool,
    positive_inf: bool = false,
    q: R = R.zero,

    const neg_inf: ExtBound = .{ .finite = false, .positive_inf = false };
    const pos_inf: ExtBound = .{ .finite = false, .positive_inf = true };

    fn fromLower(v: f64) !ExtBound {
        if (v == -model.inf) return neg_inf;
        return .{ .finite = true, .q = try R.fromF64(v) };
    }

    fn fromUpper(v: f64) !ExtBound {
        if (v == model.inf) return pos_inf;
        return .{ .finite = true, .q = try R.fromF64(v) };
    }
};

fn syncVarLower(v: *model.Variable, lo_ext: *ExtBound, q: R, stats: ?*Stats) !bool {
    noteRational(stats, q);
    if (v.kind != .continuous) {
        const ce = try ceilInt(q);
        noteRational(stats, ce);
        const f = try ce.toF64Exact();
        const f_q = try R.fromF64(f);
        if (!try f_q.eql(ce)) return error.InexactConversion;
        if (f > v.lower) {
            v.lower = if (f == 0) 0 else f;
            lo_ext.* = .{ .finite = true, .q = ce };
            return true;
        }
        return false;
    } else {
        const enc = try q.bounds();
        const f = if (enc.lower == 0) @as(f64, 0) else enc.lower;
        if (f > v.lower) {
            const f_q = try R.fromF64(f);
            v.lower = f;
            lo_ext.* = .{ .finite = true, .q = f_q };
            return true;
        }
        return false;
    }
}

fn syncVarUpper(v: *model.Variable, hi_ext: *ExtBound, q: R, stats: ?*Stats) !bool {
    noteRational(stats, q);
    if (v.kind != .continuous) {
        const fl = try floorInt(q);
        noteRational(stats, fl);
        const f = try fl.toF64Exact();
        const f_q = try R.fromF64(f);
        if (!try f_q.eql(fl)) return error.InexactConversion;
        if (f < v.upper) {
            v.upper = if (f == 0) 0 else f;
            hi_ext.* = .{ .finite = true, .q = fl };
            return true;
        }
        return false;
    } else {
        const enc = try q.bounds();
        const f = if (enc.upper == 0) @as(f64, 0) else enc.upper;
        if (f < v.upper) {
            const f_q = try R.fromF64(f);
            v.upper = f;
            hi_ext.* = .{ .finite = true, .q = f_q };
            return true;
        }
        return false;
    }
}

fn tryAttachRowFarkas(g: Allocator, work: *const model.Model, row_idx: usize, positive_sign: bool, stats: ?*Stats) !?rd.FarkasCertificate {
    const m_rows = work.constraints.items.len;
    const y = try g.alloc(R, m_rows);
    defer g.free(y);
    @memset(y, R.zero);
    y[row_idx] = if (positive_sign) R.one else .{ .num = -1, .den = 1 };
    if (rd.certifyFarkas(g, work, y, .{}, null)) |cert| {
        if (stats) |s| s.farkas_certified += 1;
        return cert;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    }
}

fn tryAttachBoundFarkas(g: Allocator, work: *const model.Model, stats: ?*Stats) !?rd.FarkasCertificate {
    if (rd.certifyBoundInfeasibility(g, work, .{}, null)) |cert| {
        if (stats) |s| s.farkas_certified += 1;
        return cert;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    }
}

/// Run checked exact-rational FBBT on a linear `Model`, returning an owned
/// `Result` containing the original `source` snapshot, `tightened` model,
/// status, tightening counts, and (when `.infeasible` and representable in
/// `i128`) an independently replayable `rational_dual.FarkasCertificate`.
pub fn presolve(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !Result {
    if (stats) |s| s.attempted += 1;
    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    errdefer source.deinit();

    var work = source.clone(g) catch |err| {
        return err;
    };
    errdefer work.deinit();

    const start = stamp(options);
    validateLinearModel(&source) catch |err| {
        recordElapsed(stats, options, start);
        if (stats) |s| s.rejected_source += 1;
        return err;
    };

    const nv = work.variables.items.len;
    const nr = work.constraints.items.len;

    const var_lo = g.alloc(ExtBound, nv) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(var_lo);
    const var_hi = g.alloc(ExtBound, nv) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(var_hi);

    var local_tightened: usize = 0;
    var local_int_tightened: usize = 0;
    var local_cont_tightened: usize = 0;
    var local_overflow_skips: usize = 0;
    var rounds_done: usize = 0;
    var status: Status = .unchanged;
    var contradiction_kind: ContradictionKind = .none;
    var contradiction_index: usize = 0;
    var farkas_cert: ?rd.FarkasCertificate = null;
    errdefer if (farkas_cert) |*fc| fc.deinit();

    // 1. Initial domain tightening: binary intersection with [0, 1] and exact
    //    integer bound rounding, plus direct variable-bound contradiction check.
    for (work.variables.items, 0..) |*v, j| {
        // Normalize -0.0 to +0.0 on bounds only if equal? Preserve exact float bits
        // unless genuinely tightened!
        if (v.kind == .binary) {
            if (v.lower < 0) {
                v.lower = 0;
                local_tightened += 1;
                local_int_tightened += 1;
            }
            if (v.upper > 1) {
                v.upper = 1;
                local_tightened += 1;
                local_int_tightened += 1;
            }
        }
        if (v.kind != .continuous) {
            if (std.math.isFinite(v.lower) and v.lower != @round(v.lower)) {
                const ce = @ceil(v.lower);
                if (ce > v.lower) {
                    v.lower = if (ce == 0) 0 else ce;
                    local_tightened += 1;
                    local_int_tightened += 1;
                }
            }
            if (std.math.isFinite(v.upper) and v.upper != @round(v.upper)) {
                const fl = @floor(v.upper);
                if (fl < v.upper) {
                    v.upper = if (fl == 0) 0 else fl;
                    local_tightened += 1;
                    local_int_tightened += 1;
                }
            }
        }
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower > v.upper) {
            status = .infeasible;
            contradiction_kind = .variable_bound;
            contradiction_index = j;
            break;
        }
    }

    if (status == .infeasible) {
        farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
    } else {
        // Direct constraint range contradiction L_r > U_r check (independent of i128 conversion).
        for (work.constraints.items, 0..) |row, r_idx| {
            if (std.math.isFinite(row.lower) and std.math.isFinite(row.upper) and row.lower > row.upper) {
                status = .infeasible;
                contradiction_kind = .constraint_range;
                contradiction_index = r_idx;
                farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                break;
            }
        }
    }

    // Initialize exact rational variable bounds where representable in checked i128.
    const var_ok = g.alloc(bool, nv) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer g.free(var_ok);
    @memset(var_ok, false);

    if (status != .infeasible) {
        for (work.variables.items, 0..) |v, j| {
            const lo = ExtBound.fromLower(v.lower) catch {
                local_overflow_skips += 1;
                continue;
            };
            const hi = ExtBound.fromUpper(v.upper) catch {
                local_overflow_skips += 1;
                continue;
            };
            if (lo.finite) noteRational(stats, lo.q);
            if (hi.finite) noteRational(stats, hi.q);
            if (lo.finite and hi.finite and rationalLess(hi.q, lo.q)) {
                status = .infeasible;
                contradiction_kind = .variable_bound;
                contradiction_index = j;
                farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                break;
            }
            var_lo[j] = lo;
            var_hi[j] = hi;
            var_ok[j] = true;
        }
    }

    // Pre-convert row bounds and term coefficients where representable; rows with
    // unrepresentable dyadics (e.g. 1e-40 or 1e40) skip cleanly without corrupting bounds.
    const RowExact = struct {
        ok: bool = false,
        lo: ExtBound = ExtBound.neg_inf,
        hi: ExtBound = ExtBound.pos_inf,
        coeffs: []R = &.{},
    };
    const rows_exact = g.alloc(RowExact, nr) catch |err| {
        recordElapsed(stats, options, start);
        return err;
    };
    defer {
        for (rows_exact) |re| if (re.coeffs.len != 0) g.free(re.coeffs);
        g.free(rows_exact);
    }
    @memset(rows_exact, .{});

    if (status != .infeasible and options.max_rounds > 0) {
        for (work.constraints.items, 0..) |row, r_idx| {
            const r_lo = ExtBound.fromLower(row.lower) catch {
                local_overflow_skips += 1;
                continue;
            };
            const r_hi = ExtBound.fromUpper(row.upper) catch {
                local_overflow_skips += 1;
                continue;
            };
            if (r_lo.finite) noteRational(stats, r_lo.q);
            if (r_hi.finite) noteRational(stats, r_hi.q);
            const coeffs = g.alloc(R, row.terms.len) catch |err| {
                recordElapsed(stats, options, start);
                return err;
            };
            var row_valid = true;
            for (row.terms, coeffs) |t, *dst| {
                if (!var_ok[t.variable]) {
                    row_valid = false;
                    break;
                }
                dst.* = R.fromF64(t.coefficient) catch {
                    local_overflow_skips += 1;
                    row_valid = false;
                    break;
                };
                noteRational(stats, dst.*);
            }
            if (!row_valid) {
                g.free(coeffs);
                continue;
            }
            rows_exact[r_idx] = .{ .ok = true, .lo = r_lo, .hi = r_hi, .coeffs = coeffs };
        }
    }

    // 2. Bounded iterative exact-rational FBBT loop.
    if (status != .infeasible) {
        round_loop: for (0..options.max_rounds) |_| {
            if (options.max_time_ns) |budget_ns| {
                if (options.clock != null and elapsed(options, start) >= budget_ns) {
                    if (stats) |s| s.stopped_budget += 1;
                    break :round_loop;
                }
            }
            rounds_done += 1;
            var changed_in_round = false;

            row_loop: for (work.constraints.items, rows_exact, 0..) |row, re, r_idx| {
                if (!re.ok) continue;

                // Handle empty (0-term) rows explicitly in exact rationals.
                if (row.terms.len == 0) {
                    if (re.hi.finite and re.hi.q.num < 0) {
                        status = .infeasible;
                        contradiction_kind = .constraint_upper;
                        contradiction_index = r_idx;
                        farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, true, stats);
                        break :round_loop;
                    }
                    if (re.lo.finite and re.lo.q.num > 0) {
                        status = .infeasible;
                        contradiction_kind = .constraint_lower;
                        contradiction_index = r_idx;
                        farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, false, stats);
                        break :round_loop;
                    }
                    continue;
                }

                // Accumulate row activity min_act (with inf_min count) and max_act (with inf_max count)
                // using O(nnz) prefix/total accumulation when no overflow occurs, or exact per-term
                // fallback if intermediate subtraction would need a single missing infinite term.
                var min_finite = R.zero;
                var min_inf_count: usize = 0;
                var min_inf_term: usize = 0;

                var max_finite = R.zero;
                var max_inf_count: usize = 0;
                var max_inf_term: usize = 0;

                for (row.terms, re.coeffs, 0..) |t, a_k, k| {
                    if (a_k.isZero()) continue;
                    const j = t.variable;
                    if (!var_ok[j]) continue :row_loop;

                    // Term minimum contribution: a_k > 0 uses var_lo[j], a_k < 0 uses var_hi[j].
                    const min_b = if (a_k.num > 0) var_lo[j] else var_hi[j];
                    if (min_b.finite) {
                        const prod = a_k.mul(min_b.q) catch {
                            local_overflow_skips += 1;
                            continue :row_loop;
                        };
                        min_finite = min_finite.add(prod) catch {
                            local_overflow_skips += 1;
                            continue :row_loop;
                        };
                    } else {
                        min_inf_count += 1;
                        min_inf_term = k;
                    }

                    // Term maximum contribution: a_k > 0 uses var_hi[j], a_k < 0 uses var_lo[j].
                    const max_b = if (a_k.num > 0) var_hi[j] else var_lo[j];
                    if (max_b.finite) {
                        const prod = a_k.mul(max_b.q) catch {
                            local_overflow_skips += 1;
                            continue :row_loop;
                        };
                        max_finite = max_finite.add(prod) catch {
                            local_overflow_skips += 1;
                            continue :row_loop;
                        };
                    } else {
                        max_inf_count += 1;
                        max_inf_term = k;
                    }
                }
                noteRational(stats, min_finite);
                noteRational(stats, max_finite);

                // Check whole-row exact infeasibility:
                // 1) min_act > row.upper (when min_inf_count == 0 and re.hi.finite)
                if (min_inf_count == 0 and re.hi.finite and rationalLess(re.hi.q, min_finite)) {
                    status = .infeasible;
                    contradiction_kind = .constraint_upper;
                    contradiction_index = r_idx;
                    farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, true, stats);
                    break :round_loop;
                }
                // 2) max_act < row.lower (when max_inf_count == 0 and re.lo.finite)
                if (max_inf_count == 0 and re.lo.finite and rationalLess(max_finite, re.lo.q)) {
                    status = .infeasible;
                    contradiction_kind = .constraint_lower;
                    contradiction_index = r_idx;
                    farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, false, stats);
                    break :round_loop;
                }

                // Propagate tightened bounds to each term k in row.
                for (row.terms, re.coeffs, 0..) |t, a_k, k| {
                    if (a_k.isZero()) continue;
                    const j = t.variable;
                    const v = &work.variables.items[j];

                    // Upper-bound constraint (a_k * x_j + rest <= U_r):
                    // Residual min_other is finite iff min_inf_count == 0 or (min_inf_count == 1 and min_inf_term == k).
                    if (re.hi.finite and (min_inf_count == 0 or (min_inf_count == 1 and min_inf_term == k))) {
                        const min_other: ?R = blk: {
                            if (min_inf_count == 1) break :blk min_finite;
                            const self_b = if (a_k.num > 0) var_lo[j] else var_hi[j];
                            const self_prod = a_k.mul(self_b.q) catch {
                                local_overflow_skips += 1;
                                break :blk null;
                            };
                            break :blk min_finite.sub(self_prod) catch {
                                local_overflow_skips += 1;
                                break :blk null;
                            };
                        };
                        if (min_other) |mo| {
                            if (re.hi.q.sub(mo)) |numer| {
                                if (numer.div(a_k)) |cand| {
                                    if (a_k.num > 0) {
                                        // x_j <= cand: first check exact contradiction against current var_lo[j]!
                                        if (var_lo[j].finite and rationalLess(cand, var_lo[j].q)) {
                                            status = .infeasible;
                                            contradiction_kind = .constraint_upper;
                                            contradiction_index = r_idx;
                                            farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, true, stats);
                                            break :round_loop;
                                        }
                                        if (syncVarUpper(v, &var_hi[j], cand, stats)) |did| {
                                            if (did) {
                                                changed_in_round = true;
                                                local_tightened += 1;
                                                if (v.kind != .continuous) local_int_tightened += 1 else local_cont_tightened += 1;
                                                if (var_lo[j].finite and rationalLess(var_hi[j].q, var_lo[j].q)) {
                                                    status = .infeasible;
                                                    contradiction_kind = .variable_bound;
                                                    contradiction_index = j;
                                                    farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                                                    break :round_loop;
                                                }
                                                // Keep running min/max totals synchronized with updated var_hi[j]!
                                                continue :row_loop;
                                            }
                                        } else |_| {
                                            local_overflow_skips += 1;
                                        }
                                    } else {
                                        // a_k < 0 => x_j >= cand: check exact contradiction against current var_hi[j]!
                                        if (var_hi[j].finite and rationalLess(var_hi[j].q, cand)) {
                                            status = .infeasible;
                                            contradiction_kind = .constraint_upper;
                                            contradiction_index = r_idx;
                                            farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, true, stats);
                                            break :round_loop;
                                        }
                                        if (syncVarLower(v, &var_lo[j], cand, stats)) |did| {
                                            if (did) {
                                                changed_in_round = true;
                                                local_tightened += 1;
                                                if (v.kind != .continuous) local_int_tightened += 1 else local_cont_tightened += 1;
                                                if (var_hi[j].finite and rationalLess(var_hi[j].q, var_lo[j].q)) {
                                                    status = .infeasible;
                                                    contradiction_kind = .variable_bound;
                                                    contradiction_index = j;
                                                    farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                                                    break :round_loop;
                                                }
                                                continue :row_loop;
                                            }
                                        } else |_| {
                                            local_overflow_skips += 1;
                                        }
                                    }
                                } else |_| {
                                    local_overflow_skips += 1;
                                }
                            } else |_| {
                                local_overflow_skips += 1;
                            }
                        }
                    }

                    // Lower-bound constraint (a_k * x_j + rest >= L_r):
                    // Residual max_other is finite iff max_inf_count == 0 or (max_inf_count == 1 and max_inf_term == k).
                    if (re.lo.finite and (max_inf_count == 0 or (max_inf_count == 1 and max_inf_term == k))) {
                        const max_other: ?R = blk: {
                            if (max_inf_count == 1) break :blk max_finite;
                            const self_b = if (a_k.num > 0) var_hi[j] else var_lo[j];
                            const self_prod = a_k.mul(self_b.q) catch {
                                local_overflow_skips += 1;
                                break :blk null;
                            };
                            break :blk max_finite.sub(self_prod) catch {
                                local_overflow_skips += 1;
                                break :blk null;
                            };
                        };
                        if (max_other) |mo| {
                            if (re.lo.q.sub(mo)) |numer| {
                                if (numer.div(a_k)) |cand| {
                                    if (a_k.num > 0) {
                                        // x_j >= cand
                                        if (var_hi[j].finite and rationalLess(var_hi[j].q, cand)) {
                                            status = .infeasible;
                                            contradiction_kind = .constraint_lower;
                                            contradiction_index = r_idx;
                                            farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, false, stats);
                                            break :round_loop;
                                        }
                                        if (syncVarLower(v, &var_lo[j], cand, stats)) |did| {
                                            if (did) {
                                                changed_in_round = true;
                                                local_tightened += 1;
                                                if (v.kind != .continuous) local_int_tightened += 1 else local_cont_tightened += 1;
                                                if (var_hi[j].finite and rationalLess(var_hi[j].q, var_lo[j].q)) {
                                                    status = .infeasible;
                                                    contradiction_kind = .variable_bound;
                                                    contradiction_index = j;
                                                    farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                                                    break :round_loop;
                                                }
                                                continue :row_loop;
                                            }
                                        } else |_| {
                                            local_overflow_skips += 1;
                                        }
                                    } else {
                                        // a_k < 0 => x_j <= cand
                                        if (var_lo[j].finite and rationalLess(cand, var_lo[j].q)) {
                                            status = .infeasible;
                                            contradiction_kind = .constraint_lower;
                                            contradiction_index = r_idx;
                                            farkas_cert = try tryAttachRowFarkas(g, &work, r_idx, false, stats);
                                            break :round_loop;
                                        }
                                        if (syncVarUpper(v, &var_hi[j], cand, stats)) |did| {
                                            if (did) {
                                                changed_in_round = true;
                                                local_tightened += 1;
                                                if (v.kind != .continuous) local_int_tightened += 1 else local_cont_tightened += 1;
                                                if (var_lo[j].finite and rationalLess(var_hi[j].q, var_lo[j].q)) {
                                                    status = .infeasible;
                                                    contradiction_kind = .variable_bound;
                                                    contradiction_index = j;
                                                    farkas_cert = try tryAttachBoundFarkas(g, &work, stats);
                                                    break :round_loop;
                                                }
                                                continue :row_loop;
                                            }
                                        } else |_| {
                                            local_overflow_skips += 1;
                                        }
                                    }
                                } else |_| {
                                    local_overflow_skips += 1;
                                }
                            } else |_| {
                                local_overflow_skips += 1;
                            }
                        }
                    }
                }
            }

            if (!changed_in_round) break :round_loop;
        }
    }

    var fixed_count: usize = 0;
    if (status != .infeasible) {
        var any_diff = false;
        for (source.variables.items, work.variables.items) |sv, wv| {
            if (sv.lower != wv.lower or sv.upper != wv.upper) any_diff = true;
            if (std.math.isFinite(wv.lower) and wv.lower == wv.upper and !(std.math.isFinite(sv.lower) and sv.lower == sv.upper)) {
                fixed_count += 1;
            }
        }
        status = if (any_diff) .tightened else .unchanged;
    }

    recordElapsed(stats, options, start);
    if (!sameModel(&source, m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    var result = Result{
        .allocator = g,
        .source = source,
        .tightened = work,
        .status = status,
        .rounds = rounds_done,
        .tightened_bounds = local_tightened,
        .fixed_variables = fixed_count,
        .overflow_skips = local_overflow_skips,
        .contradiction_kind = contradiction_kind,
        .contradiction_index = contradiction_index,
        .farkas = farkas_cert,
    };
    // Ownership moved into `result`; prevent double-free on subsequent verify check.
    source = model.Model.init(g);
    work = model.Model.init(g);
    farkas_cert = null;
    errdefer result.deinit();

    if (!try result.verify(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.InvalidPresolve;
    }

    if (stats) |s| {
        s.rounds +|= rounds_done;
        s.tightened_bounds +|= local_tightened;
        s.tightened_integer +|= local_int_tightened;
        s.tightened_continuous +|= local_cont_tightened;
        s.fixed_variables +|= fixed_count;
        s.overflow_skips +|= local_overflow_skips;
        if (status == .infeasible) s.infeasible_detected += 1;
    }
    return result;
}

/// Atomic in-place wrapper around `presolve`: stages all work on an owned
/// clone, checks `Clock.now` source-snapshot invariance (`error.SourceMutated`)
/// and OOM safety BEFORE mutating `m.variables`, and commits tightened variable
/// bounds without allocating or invoking callbacks. On `.infeasible`, leaves
/// `m` untouched so callers can inspect `.infeasible` cleanly (or inspect full
/// Farkas certificates via `presolve`).
pub fn tightenInPlace(
    m: *model.Model,
    options: Options,
    stats: ?*Stats,
) !Status {
    var res = try presolve(m.allocator, m, options, stats);
    defer res.deinit();
    if (res.status == .tightened) {
        for (m.variables.items, res.tightened.variables.items) |*dst, src| {
            dst.lower = src.lower;
            dst.upper = src.upper;
        }
    }
    return res.status;
}
