//! Checked exact-rational Zero-Half (`{0, 1/2}`) Chvátal–Gomory cut separation
//! and independent proof verification (`extremum.exact_zero_half`, v0.2.6).
//!
//! Built on checked `i128` / `i256` exact arithmetic (`rational_basis.Rational`):
//! - Collects tight / near-tight (`slack < 1`) oriented original constraints over
//!   integer/binary variables, clears exact dyadic denominators per row to exact
//!   primitive `i128` integer rows `A_i x <= B_i`, and computes effective mod-2
//!   RHS parities accounting for tight variable bounds (`x_j = l_j` or `u_j`).
//! - Performs bit-packed (`u64`) **GF(2) Gaussian elimination** with minimum-support
//!   pivot selection and greedy even-nullspace support reduction to uncover minimal
//!   odd-RHS row subsets (3+ row odd-cycle, Edmonds blossom, and 2-matching cuts
//!   that 1-row MIR and 2-row aggregated MIR cannot represent!).
//! - Sums the subset in checked `i128`, applies exact integer bound parity fixes
//!   (`.lower_half`: `-x_j <= -eff_lo_j`, `.upper_half`: `+x_j <= eff_hi_j`) so
//!   every integer coefficient is strictly EVEN (`adj_c[j] % 2 == 0`), every
//!   continuous coefficient is `0`, and `adj_rhs` is strictly ODD (`adj_rhs & 1 == 1`).
//! - Divides coefficients by `2` (`@divExact`) and floors RHS (`@divFloor(adj_rhs, 2)`),
//!   normalizes to primitive integers (`gcd == 1`), verifies lossless binary64 storage
//!   and canonical shift representability, verifies strict LP violation via exact
//!   4352-bit `certificate.Sum`, and independently replays every proof on the
//!   **ORIGINAL unrelaxed MILP** via `ZeroHalfProof.verify`.
//! - Enforces sticky `ClockGuard` (ZERO `Clock.now` callbacks after final `guard.check()`,
//!   NO `defer` timing callbacks!) and single-`defer` OOM-atomic batch admission.
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const rp = @import("rational_presolve.zig");
const Allocator = std.mem.Allocator;
const clock_guard = @import("clock_guard.zig");
const ObserverLatch = clock_guard.ObserverLatch;
const GuardedClock = clock_guard.GuardedClock;

pub const R = rb.Rational;

/// Optional timing observer. Must not mutate models or LP vectors; transient
/// value-level mutations during callbacks are caught by a sticky `ClockGuard`
/// and fail closed (`error.SourceMutated` or atomic zero-cut rollback).
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const RowSign = enum {
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const RowRef = struct {
    row: usize,
    sign: RowSign,
};

pub const BoundAdjust = enum {
    /// No bound parity fix; requires `sum_c[j]` even (integer/binary) or `sum_c[j] == 0` (continuous).
    none,
    /// Integer/binary odd `sum_c[j]`: adds `(-x_j <= -eff_lo_j)` so `adj_c[j] = sum_c[j] - 1` (even), `adj_rhs -= eff_lo_j`.
    lower_half,
    /// Integer/binary odd `sum_c[j]`: adds `(+x_j <= eff_hi_j)` so `adj_c[j] = sum_c[j] + 1` (even), `adj_rhs += eff_hi_j`.
    upper_half,
};

pub const Options = struct {
    /// Maximum number of tight/near-tight oriented original rows entered into GF(2) elimination.
    max_candidate_rows: usize = 256,
    /// Maximum number of original rows combined into a single `{0, 1/2}`-CG cut.
    max_rows_in_cut: usize = 32,
    /// Maximum per-row positive denominator-clearing integer scale considered by `separate`.
    max_row_scale: u128 = 64,
    max_cuts_per_round: usize = 8,
    max_total_cuts: usize = 64,
    /// Optional cap on primitive integer `|int_coeffs[j]|` and `|int_rhs|` (`null` = any exact binary64 integer).
    max_coeff_mag: ?u128 = null,
    /// Default primitive integer magnitude cap applied by `separate` when `max_coeff_mag == null`.
    max_separate_coeff: u128 = 1 << 16,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    rounds: usize = 0,
    node_rounds: usize = 0,
    node_admitted: usize = 0,
    stopped_budget: usize = 0,
    gf2_passes: usize = 0,
    candidate_rows: usize = 0,
    odd_subsets_found: usize = 0,
    compiled: usize = 0,
    admitted: usize = 0,
    no_violation: usize = 0,
    even_rhs: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    rejected_source: usize = 0,
    max_subset_size: usize = 0,
    max_coeff_bits: usize = 0,
    derive_ns: u64 = 0,
    verify_ns: u64 = 0,
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

inline fn bitsEq(a: f64, b: f64) bool {
    return @as(u64, @bitCast(a)) == @as(u64, @bitCast(b));
}

inline fn isNegZero(v: f64) bool {
    return @as(u64, @bitCast(v)) == 0x8000_0000_0000_0000;
}

inline fn canonZero(v: f64) f64 {
    return if (isNegZero(v)) 0.0 else v;
}

inline fn isOdd(v: i128) bool {
    return (@as(u128, @bitCast(v)) & 1) == 1;
}

fn magnitude(n: i128) !u128 {
    if (n == std.math.minInt(i128)) return error.Overflow;
    return @intCast(if (n < 0) -n else n);
}

fn bitWidth(n: u128) usize {
    return if (n == 0) 0 else @intCast(128 - @clz(n));
}

fn lcmPos(a: i128, b: i128) !i128 {
    if (a <= 0 or b <= 0) return error.InvalidRational;
    const ua: u128 = @intCast(a);
    const ub: u128 = @intCast(b);
    const g_val: i128 = @intCast(std.math.gcd(ua, ub));
    return std.math.mul(i128, @divExact(a, g_val), b);
}

fn rationalLess(a: R, b: R) bool {
    const lhs: i256 = @as(i256, a.num) * @as(i256, b.den);
    const rhs: i256 = @as(i256, b.num) * @as(i256, a.den);
    return lhs < rhs;
}

fn sameModelExact(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        !bitsEq(a.objective_offset, b.objective_offset) or
        a.objective_sense != b.objective_sense or
        a.quadratic.items.len != 0 or b.quadratic.items.len != 0 or
        a.cones.items.len != 0 or b.cones.items.len != 0)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |x, y| {
        if (!bitsEq(x.lower, y.lower) or !bitsEq(x.upper, y.upper) or !bitsEq(x.cost, y.cost) or x.kind != y.kind) {
            return false;
        }
    }
    for (a.constraints.items, b.constraints.items) |x, y| {
        if (!bitsEq(x.lower, y.lower) or !bitsEq(x.upper, y.upper) or x.terms.len != y.terms.len) return false;
        for (x.terms, y.terms) |u, v| {
            if (u.variable != v.variable or !bitsEq(u.coefficient, v.coefficient)) return false;
        }
    }
    return true;
}

fn sameSliceBits(a: []const f64, b: []const f64) bool {
    if (a.len != b.len) return false;
    for (a, b) |u, v| {
        if (!bitsEq(u, v)) return false;
    }
    return true;
}

const ClockGuard = struct {
    orig_snap: *const model.Model,
    orig_live: *const model.Model,
    target_snap: ?*const model.Model = null,
    target_live: ?*const model.Model = null,
    lp_source: ?*const model.Model = null,
    lp_live: ?*const model.LpSolution = null,
    x_snap: []const f64,
    x_live: []const f64,
    inner: ?Clock,
    mutated: bool = false,
    observer: ObserverLatch = .{},

    fn latch(g: *ClockGuard) void {
        if (g.mutated) return;
        if (!sameModelExact(g.orig_snap, g.orig_live) or !sameSliceBits(g.x_snap, g.x_live)) {
            g.mutated = true;
            return;
        }
        // Check the live LP field, not only the captured slice: callbacks may
        // rebind lp.x or change lp.status without touching its old allocation.
        if (g.lp_live) |lp| {
            if (lp.status != .optimal or !sameSliceBits(g.x_snap, lp.x)) {
                g.mutated = true;
                return;
            }
        }
        if (g.target_snap) |ts| {
            if (g.target_live) |tl| {
                if (!sameModelExact(ts, tl)) {
                    g.mutated = true;
                    return;
                }
            }
            if (g.lp_source) |ls| {
                if (!sameModelExact(ts, ls)) {
                    g.mutated = true;
                    return;
                }
            }
        }
    }

    fn check(g: *ClockGuard) bool {
        g.observer.sync();
        g.mutated = g.mutated or g.observer.mutated;
        g.latch();
        if (g.mutated) g.observer.rejectSource();
        return !g.mutated;
    }

    fn validate(ctx: *anyopaque) bool {
        const g: *ClockGuard = @ptrCast(@alignCast(ctx));
        return g.check();
    }
};

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.NonFinite;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost)) return error.NonFinite;
        if (std.math.isNan(v.lower) or std.math.isNan(v.upper) or v.lower == model.inf or v.upper == -model.inf) {
            return error.InvalidBounds;
        }
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf) {
            return error.InvalidBounds;
        }
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

const EffectiveVarBounds = struct {
    has_lo: bool,
    lo: R,
    lo_f64: f64,
    has_hi: bool,
    hi: R,
    hi_f64: f64,
};

fn effectiveVarBounds(v: model.Variable) !EffectiveVarBounds {
    if (v.kind == .continuous) {
        const has_lo = std.math.isFinite(v.lower);
        const has_hi = std.math.isFinite(v.upper);
        const lo = if (has_lo) try R.fromF64(v.lower) else R.zero;
        const hi = if (has_hi) try R.fromF64(v.upper) else R.zero;
        if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
        return .{
            .has_lo = has_lo,
            .lo = lo,
            .lo_f64 = v.lower,
            .has_hi = has_hi,
            .hi = hi,
            .hi_f64 = v.upper,
        };
    }

    var has_lo = std.math.isFinite(v.lower);
    var lo = if (has_lo) try rp.ceilInt(try R.fromF64(v.lower)) else R.zero;
    var lo_f64 = if (has_lo) @ceil(v.lower) else -model.inf;

    var has_hi = std.math.isFinite(v.upper);
    var hi = if (has_hi) try rp.floorInt(try R.fromF64(v.upper)) else R.zero;
    var hi_f64 = if (has_hi) @floor(v.upper) else model.inf;

    if (v.kind == .binary) {
        if (!has_lo or rationalLess(lo, R.zero)) {
            has_lo = true;
            lo = R.zero;
            lo_f64 = 0.0;
        }
        if (!has_hi or rationalLess(R.one, hi)) {
            has_hi = true;
            hi = R.one;
            hi_f64 = 1.0;
        }
    }
    if (has_lo and has_hi and rationalLess(hi, lo)) return error.InfeasibleBounds;
    return .{
        .has_lo = has_lo,
        .lo = lo,
        .lo_f64 = lo_f64,
        .has_hi = has_hi,
        .hi = hi,
        .hi_f64 = hi_f64,
    };
}

/// Parses an oriented original constraint `(row_idx, sign)` into exact aggregated `Rational`
/// entries `a_acc[j]` (only writing touched indices into `nz_out`), computes the exact minimal
/// positive integer denominator-clearing scale `scale = lcm(dens)`, and returns `(scale, b_int)`.
fn parseAndScaleOrientedRow(
    g: Allocator,
    m: *const model.Model,
    row_ref: RowRef,
    a_acc: []R,
    a_mark: []usize,
    stamp_val: usize,
    nz_out: *std.ArrayList(usize),
) !struct { scale: i128, rhs_int: i128 } {
    const n = m.variables.items.len;
    if (row_ref.row >= m.constraints.items.len) return error.InvalidRow;
    const r = m.constraints.items[row_ref.row];
    const raw_b = if (row_ref.sign == .upper) r.upper else r.lower;
    if (!std.math.isFinite(raw_b)) return error.InfiniteRowBound;

    var b_q = try R.fromF64(raw_b);
    if (row_ref.sign == .lower) b_q = try b_q.neg();

    nz_out.clearRetainingCapacity();
    for (r.terms) |t| {
        if (t.variable >= n) return error.InvalidTerm;
        var q = try R.fromF64(t.coefficient);
        if (row_ref.sign == .lower) q = try q.neg();
        if (a_mark[t.variable] != stamp_val) {
            a_mark[t.variable] = stamp_val;
            a_acc[t.variable] = q;
            try nz_out.append(g, t.variable);
        } else {
            a_acc[t.variable] = try a_acc[t.variable].add(q);
        }
    }

    var scale: i128 = b_q.den;
    for (nz_out.items) |j| {
        const aj = a_acc[j];
        if (!aj.isZero()) {
            scale = try lcmPos(scale, aj.den);
        }
    }
    const scale_q = try R.init(scale, 1);
    const rhs_scaled = try b_q.mul(scale_q);
    if (rhs_scaled.den != 1) return error.InvalidRational;

    for (nz_out.items) |j| {
        if (!a_acc[j].isZero()) {
            const sj = try a_acc[j].mul(scale_q);
            if (sj.den != 1) return error.InvalidRational;
            a_acc[j] = sj;
        }
    }
    return .{ .scale = scale, .rhs_int = rhs_scaled.num };
}

/// Self-contained certificate of an exact-rational `{0, 1/2}` Chvátal–Gomory cut
/// `sum_{t in terms} t.coefficient * x_{t.variable} <= rhs` derived purely from the
/// ORIGINAL unrelaxed MILP `source`.
pub const ZeroHalfProof = struct {
    allocator: Allocator,
    source: model.Model,
    /// Strictly increasing distinct original constraint rows `(row_t, sign_t)`.
    rows: []RowRef,
    /// Exact minimal positive denominator-clearing integer scale for each row in `rows`.
    row_scales: []i128,
    /// Per-variable exact integer bound parity adjustments.
    adjusts: []BoundAdjust,
    /// Exact integer coefficients after summing rows + bound adjustments (all even, continuous = 0).
    adj_coeffs: []i128,
    /// Exact odd integer RHS after summing rows + bound adjustments (`isOdd(adj_rhs)`).
    adj_rhs: i128,
    /// Exact GCD divisor `>= 1` reducing `(adj_coeffs / 2, floor(adj_rhs / 2))` to primitive `(int_coeffs, int_rhs)`.
    norm_gcd: i128,
    /// Primitive exact integer cut coefficients (`gcd(|int_coeffs|, |int_rhs|) == 1`).
    int_coeffs: []i128,
    int_rhs: i128,
    /// Lossless binary64 stored cut row (`sum t.coefficient * x_{t.variable} <= rhs`).
    terms: []model.Term,
    rhs: f64,

    pub fn deinit(p: *ZeroHalfProof) void {
        p.source.deinit();
        p.allocator.free(p.rows);
        p.allocator.free(p.row_scales);
        p.allocator.free(p.adjusts);
        p.allocator.free(p.adj_coeffs);
        p.allocator.free(p.int_coeffs);
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const ZeroHalfProof, m: *const model.Model) bool {
        return sameModelExact(&p.source, m);
    }

    /// Independently re-verifies every step in checked exact `i128` / `Rational` arithmetic
    /// directly on `m` (the ORIGINAL unrelaxed MILP):
    /// 1. `source` bit-matches `m` and is a valid linear model;
    /// 2. `rows` is non-empty, strictly increasing (`rows[t-1].row < rows[t].row`), every
    ///    `(row, sign)` has a finite bound, and `row_scales[t]` equals the exact minimal
    ///    denominator-clearing positive integer LCM for that row;
    /// 3. Exact `i128` summation over all scaled rows + exact `adjusts[j]` replay on `m`'s
    ///    effective integer/binary bounds yields `adj_coeffs` (every integer/binary coeff EVEN,
    ///    every continuous coeff `0`) and strictly ODD `adj_rhs`;
    /// 4. Exact division by 2 (`@divExact`), Euclidean floor (`@divFloor(adj_rhs, 2)`), and
    ///    primitive GCD normalization (`norm_gcd >= 1`, `gcd == 1`) reproduce `(int_coeffs, int_rhs)`;
    /// 5. Lossless binary64 `terms` and `rhs` (canonical non-`-0.0`, sorted, zero dropped terms)
    ///    and exact canonical shift representability via `cert.Sum` when all variable lower bounds are finite.
    pub fn verify(p: *const ZeroHalfProof, m: *const model.Model) !bool {
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;

        const n = m.variables.items.len;
        const nrows = m.constraints.items.len;
        if (n == 0 or nrows == 0 or p.rows.len == 0) return false;
        if (p.row_scales.len != p.rows.len or p.adjusts.len != n or
            p.adj_coeffs.len != n or p.int_coeffs.len != n) return false;
        if (p.norm_gcd <= 0) return false;

        for (p.rows, p.row_scales, 0..) |rr, sc, t| {
            if (rr.row >= nrows or sc <= 0) return false;
            if (t > 0 and p.rows[t - 1].row >= rr.row) return false;
        }

        const sum_c = try p.allocator.alloc(i128, n);
        defer p.allocator.free(sum_c);
        @memset(sum_c, 0);

        const row_acc = try p.allocator.alloc(R, n);
        defer p.allocator.free(row_acc);
        @memset(row_acc, R.zero);

        const row_mark = try p.allocator.alloc(usize, n);
        defer p.allocator.free(row_mark);
        @memset(row_mark, 0);

        var row_nz: std.ArrayList(usize) = .empty;
        defer row_nz.deinit(p.allocator);

        var sum_b: i128 = 0;
        for (p.rows, p.row_scales, 0..) |rr, exp_scale, t| {
            const parsed = parseAndScaleOrientedRow(p.allocator, m, rr, row_acc, row_mark, t + 1, &row_nz) catch |err| {
                if (err == error.OutOfMemory) return err;
                return false;
            };
            if (parsed.scale != exp_scale) return false;
            sum_b = std.math.add(i128, sum_b, parsed.rhs_int) catch return false;
            for (row_nz.items) |j| {
                const aj = row_acc[j];
                if (!aj.isZero()) {
                    if (aj.den != 1) return false;
                    sum_c[j] = std.math.add(i128, sum_c[j], aj.num) catch return false;
                }
            }
        }

        var exp_adj_b: i128 = sum_b;
        for (0..n) |j| {
            const mv = m.variables.items[j];
            const cj = sum_c[j];
            var exp_adj_c: i128 = cj;
            switch (p.adjusts[j]) {
                .none => {
                    if (mv.kind == .continuous) {
                        if (cj != 0) return false;
                    } else {
                        if (isOdd(cj)) return false;
                    }
                },
                .lower_half => {
                    if (mv.kind == .continuous or !isOdd(cj)) return false;
                    const eb = effectiveVarBounds(mv) catch return false;
                    if (!eb.has_lo or eb.lo.den != 1) return false;
                    exp_adj_c = std.math.sub(i128, cj, 1) catch return false;
                    exp_adj_b = std.math.sub(i128, exp_adj_b, eb.lo.num) catch return false;
                },
                .upper_half => {
                    if (mv.kind == .continuous or !isOdd(cj)) return false;
                    const eb = effectiveVarBounds(mv) catch return false;
                    if (!eb.has_hi or eb.hi.den != 1) return false;
                    exp_adj_c = std.math.add(i128, cj, 1) catch return false;
                    exp_adj_b = std.math.add(i128, exp_adj_b, eb.hi.num) catch return false;
                },
            }
            if (p.adj_coeffs[j] != exp_adj_c) return false;
        }
        if (p.adj_rhs != exp_adj_b or !isOdd(exp_adj_b)) return false;

        const half_b = @divFloor(exp_adj_b, 2);
        var g_all: u128 = magnitude(half_b) catch return false;
        var any_nonzero = false;
        for (0..n) |j| {
            const hc = @divExact(p.adj_coeffs[j], 2);
            const mag = magnitude(hc) catch return false;
            if (mag != 0) {
                any_nonzero = true;
                g_all = if (g_all == 0) mag else std.math.gcd(g_all, mag);
            }
        }
        if (!any_nonzero or g_all == 0) return false;
        const exp_gcd: i128 = std.math.cast(i128, g_all) orelse return false;
        if (p.norm_gcd != exp_gcd) return false;
        if (p.int_rhs != @divExact(half_b, exp_gcd)) return false;

        // Lossless binary64 storage check (including strict -0.0 rejection and exact round-trip).
        if (!std.math.isFinite(p.rhs) or isNegZero(p.rhs)) return false;
        const int_rhs_q = R.init(p.int_rhs, 1) catch return false;
        const rhs_rt = R.fromF64(p.rhs) catch return false;
        if (!(rhs_rt.eql(int_rhs_q) catch return false)) return false;

        var cursor: usize = 0;
        for (0..n) |j| {
            const exp_ic = @divExact(@divExact(p.adj_coeffs[j], 2), exp_gcd);
            if (p.int_coeffs[j] != exp_ic) return false;
            if (exp_ic != 0) {
                if (cursor >= p.terms.len or p.terms[cursor].variable != j) return false;
                const cf = p.terms[cursor].coefficient;
                if (!std.math.isFinite(cf) or isNegZero(cf)) return false;
                const cf_rt = R.fromF64(cf) catch return false;
                const ic_q = R.init(exp_ic, 1) catch return false;
                if (!(cf_rt.eql(ic_q) catch return false)) return false;
                cursor += 1;
            }
        }
        if (cursor != p.terms.len or p.terms.len == 0) return false;

        // Exact canonical shift representability when all variable lower bounds are finite.
        var all_finite_lo = true;
        for (m.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
            all_finite_lo = false;
            break;
        };
        if (all_finite_lo) {
            var shifted = cert.Sum{};
            shifted.add(p.rhs, 1.0);
            for (p.terms) |t| shifted.add(-t.coefficient, m.variables.items[t.variable].lower);
            if (shifted.exactValue() == null) return false;
        }
        return true;
    }
};

/// Derives and independently verifies an exact-rational `{0, 1/2}` Chvátal–Gomory cut
/// from a strictly-increasing nonempty subset of distinct oriented constraints `rows` of `m`
/// at fractional LP point `x_lp`.
///
/// Strict `ClockGuard` discipline: ZERO `Clock.now` callbacks execute after the final
/// `guard.check()` (no `defer` timing callbacks).
pub fn deriveSubset(
    g: Allocator,
    m: *const model.Model,
    rows: []const RowRef,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !ZeroHalfProof {
    if (options.clock) |c| {
        if (GuardedClock.upstream(c)) |parent| {
            parent.sync();
            if (parent.mutated) {
                if (stats) |st| st.rejected_source += 1;
                return error.SourceMutated;
            }
            if (parent.stopped) {
                if (stats) |st| st.stopped_budget += 1;
                return error.TimeLimit;
            }
        }
    }
    var src_snap = try m.clone(g);
    defer src_snap.deinit();

    const x_snap = try g.dupe(f64, x_lp);
    defer g.free(x_snap);

    const upstream_parent = if (options.clock) |c| GuardedClock.upstream(c) else null;
    var guard = ClockGuard{
        .orig_snap = &src_snap,
        .orig_live = m,
        .x_snap = x_snap,
        .x_live = x_lp,
        .inner = options.clock,
        .observer = ObserverLatch.linkShared(upstream_parent, options.max_time_ns),
    };
    errdefer guard.observer.stop();
    var wrapped = GuardedClock{
        .inner = if (options.clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &guard.observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    var g_opts = options;
    if (options.clock != null) {
        g_opts.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    }

    const derive_start = stamp(g_opts);
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }

    validateLinearModel(&src_snap) catch |err| {
        if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return err;
    };
    const n = src_snap.variables.items.len;
    const nrows = src_snap.constraints.items.len;
    if (n == 0 or nrows == 0 or x_snap.len != n) {
        if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.DimensionMismatch;
    }
    if (rows.len == 0) {
        if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.EmptySubset;
    }
    for (rows, 0..) |rr, t| {
        if (rr.row >= nrows or (t > 0 and rows[t - 1].row >= rr.row)) {
            if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.InvalidRowSubset;
        }
    }
    for (x_snap) |xv| {
        if (!std.math.isFinite(xv)) {
            if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.NonFinite;
        }
    }

    if (stats) |s| s.max_subset_size = @max(s.max_subset_size, rows.len);

    const row_scales = try g.alloc(i128, rows.len);
    var rs_owned = true;
    defer if (rs_owned) g.free(row_scales);

    const sum_c = try g.alloc(i128, n);
    defer g.free(sum_c);
    @memset(sum_c, 0);

    const row_acc = try g.alloc(R, n);
    defer g.free(row_acc);
    @memset(row_acc, R.zero);

    const row_mark = try g.alloc(usize, n);
    defer g.free(row_mark);
    @memset(row_mark, 0);

    var row_nz: std.ArrayList(usize) = .empty;
    defer row_nz.deinit(g);

    var sum_b: i128 = 0;
    for (rows, 0..) |rr, t| {
        const parsed = parseAndScaleOrientedRow(g, &src_snap, rr, row_acc, row_mark, t + 1, &row_nz) catch |err| {
            if (err == error.OutOfMemory) return err;
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return err;
        };
        row_scales[t] = parsed.scale;
        sum_b = std.math.add(i128, sum_b, parsed.rhs_int) catch {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.Overflow;
        };
        for (row_nz.items) |j| {
            const aj = row_acc[j];
            if (!aj.isZero()) {
                sum_c[j] = std.math.add(i128, sum_c[j], aj.num) catch {
                    if (stats) |s| {
                        s.skipped_domain += 1;
                        s.derive_ns +|= guard.observer.elapsed(derive_start);
                    }
                    if (!guard.check()) {
                        if (stats) |s| s.rejected_source += 1;
                        return error.SourceMutated;
                    }
                    return error.Overflow;
                };
            }
        }
    }

    const adjusts = try g.alloc(BoundAdjust, n);
    var adj_owned = true;
    defer if (adj_owned) g.free(adjusts);

    const adj_coeffs = try g.alloc(i128, n);
    var ac_owned = true;
    defer if (ac_owned) g.free(adj_coeffs);

    var adj_rhs: i128 = sum_b;

    // Track the lowest-extra-cost odd variable whose lower & upper bounds have opposite parity,
    // in case flipping that single parity choice flips `adj_rhs` from even to odd cleanly.
    var best_flip_j: ?usize = null;
    var best_flip_extra_cost: f64 = model.inf;
    var best_flip_lo: i128 = 0;
    var best_flip_hi: i128 = 0;

    for (0..n) |j| {
        const mv = src_snap.variables.items[j];
        const cj = sum_c[j];
        if (mv.kind == .continuous) {
            if (cj != 0) {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.ContinuousVariableActive;
            }
            adjusts[j] = .none;
            adj_coeffs[j] = 0;
            continue;
        }
        if (!isOdd(cj)) {
            adjusts[j] = .none;
            adj_coeffs[j] = cj;
            continue;
        }
        const eb = effectiveVarBounds(mv) catch |err| {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return err;
        };
        if (!eb.has_lo and !eb.has_hi) {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.UnboundedVariable;
        }
        const cost_lo = if (eb.has_lo) @abs(x_snap[j] - eb.lo_f64) else model.inf;
        const cost_hi = if (eb.has_hi) @abs(eb.hi_f64 - x_snap[j]) else model.inf;
        const pick_lo = eb.has_lo and (!eb.has_hi or cost_lo <= cost_hi);

        if (eb.has_lo and eb.has_hi and eb.lo.den == 1 and eb.hi.den == 1 and isOdd(eb.lo.num) != isOdd(eb.hi.num)) {
            const extra = @abs(cost_hi - cost_lo);
            if (extra < best_flip_extra_cost) {
                best_flip_extra_cost = extra;
                best_flip_j = j;
                best_flip_lo = eb.lo.num;
                best_flip_hi = eb.hi.num;
            }
        }

        if (pick_lo) {
            if (eb.lo.den != 1) {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.InvalidRational;
            }
            adjusts[j] = .lower_half;
            adj_coeffs[j] = std.math.sub(i128, cj, 1) catch {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.Overflow;
            };
            adj_rhs = std.math.sub(i128, adj_rhs, eb.lo.num) catch {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.Overflow;
            };
        } else {
            if (eb.hi.den != 1) {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.InvalidRational;
            }
            adjusts[j] = .upper_half;
            adj_coeffs[j] = std.math.add(i128, cj, 1) catch {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.Overflow;
            };
            adj_rhs = std.math.add(i128, adj_rhs, eb.hi.num) catch {
                if (stats) |s| {
                    s.skipped_domain += 1;
                    s.derive_ns +|= guard.observer.elapsed(derive_start);
                }
                if (!guard.check()) {
                    if (stats) |s| s.rejected_source += 1;
                    return error.SourceMutated;
                }
                return error.Overflow;
            };
        }
    }

    if (!isOdd(adj_rhs)) {
        // If an odd variable has opposite-parity finite lower/upper bounds with small extra slack,
        // flip that single variable's parity choice to recover an odd RHS.
        if (best_flip_j) |fj| {
            if (best_flip_extra_cost < 1.0 - 1e-5) {
                const cj = sum_c[fj];
                if (adjusts[fj] == .lower_half) {
                    const undo = std.math.add(i128, adj_rhs, best_flip_lo) catch null;
                    const redo = if (undo) |u| std.math.add(i128, u, best_flip_hi) catch null else null;
                    const nc = std.math.add(i128, cj, 1) catch null;
                    if (redo != null and nc != null) {
                        adjusts[fj] = .upper_half;
                        adj_coeffs[fj] = nc.?;
                        adj_rhs = redo.?;
                    }
                } else {
                    const undo = std.math.sub(i128, adj_rhs, best_flip_hi) catch null;
                    const redo = if (undo) |u| std.math.sub(i128, u, best_flip_lo) catch null else null;
                    const nc = std.math.sub(i128, cj, 1) catch null;
                    if (redo != null and nc != null) {
                        adjusts[fj] = .lower_half;
                        adj_coeffs[fj] = nc.?;
                        adj_rhs = redo.?;
                    }
                }
            }
        }
    }

    if (!isOdd(adj_rhs)) {
        if (stats) |s| {
            s.even_rhs += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.EvenRhs;
    }

    const int_coeffs = try g.alloc(i128, n);
    var ic_owned = true;
    defer if (ic_owned) g.free(int_coeffs);

    const half_b = @divFloor(adj_rhs, 2);
    var g_all: u128 = magnitude(half_b) catch {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    };
    var nnz: usize = 0;
    for (0..n) |j| {
        const hc = @divExact(adj_coeffs[j], 2);
        int_coeffs[j] = hc;
        const mag = magnitude(hc) catch {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.Overflow;
        };
        if (mag != 0) {
            nnz += 1;
            g_all = if (g_all == 0) mag else std.math.gcd(g_all, mag);
        }
    }
    if (nnz == 0 or g_all == 0) {
        if (stats) |s| s.derive_ns +|= guard.observer.elapsed(derive_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.ZeroCut;
    }
    const norm_gcd: i128 = std.math.cast(i128, g_all) orelse {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    };
    const int_rhs = @divExact(half_b, norm_gcd);
    var max_mag = magnitude(int_rhs) catch {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    };
    for (int_coeffs) |*ic| {
        ic.* = @divExact(ic.*, norm_gcd);
        const mag = magnitude(ic.*) catch {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.Overflow;
        };
        max_mag = @max(max_mag, mag);
    }
    if (stats) |s| s.max_coeff_bits = @max(s.max_coeff_bits, bitWidth(max_mag));

    if (g_opts.max_coeff_mag) |cap| {
        if (max_mag > cap) {
            if (stats) |s| {
                s.skipped_float += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.InexactConversion;
        }
    }

    const rhs_q = R.init(int_rhs, 1) catch {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    };
    const rhs_f64 = canonZero(rhs_q.toF64Exact() catch {
        if (stats) |s| {
            s.skipped_float += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.InexactConversion;
    });
    if (!std.math.isFinite(rhs_f64)) {
        if (stats) |s| {
            s.skipped_float += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.InexactConversion;
    }

    const terms = try g.alloc(model.Term, nnz);
    var terms_owned = true;
    defer if (terms_owned) g.free(terms);

    var cursor: usize = 0;
    var norm_sq: f64 = 0.0;
    for (int_coeffs, 0..) |ic, j| if (ic != 0) {
        const ic_q = R.init(ic, 1) catch {
            if (stats) |s| {
                s.skipped_domain += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.Overflow;
        };
        const cf = canonZero(ic_q.toF64Exact() catch {
            if (stats) |s| {
                s.skipped_float += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.InexactConversion;
        });
        if (!std.math.isFinite(cf)) {
            if (stats) |s| {
                s.skipped_float += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.InexactConversion;
        }
        terms[cursor] = .{ .variable = j, .coefficient = cf };
        cursor += 1;
        norm_sq += cf * cf;
    };
    if (!std.math.isFinite(norm_sq) or !(norm_sq > 0.0)) {
        if (stats) |s| {
            s.skipped_float += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.InexactConversion;
    }

    // Exact canonical shift representability when all model lower bounds are finite.
    var all_finite_lo = true;
    for (src_snap.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
        all_finite_lo = false;
        break;
    };
    if (all_finite_lo) {
        var shifted = cert.Sum{};
        shifted.add(rhs_f64, 1.0);
        for (terms) |t| shifted.add(-t.coefficient, src_snap.variables.items[t.variable].lower);
        if (shifted.exactValue() == null) {
            if (stats) |s| {
                s.skipped_float += 1;
                s.derive_ns +|= guard.observer.elapsed(derive_start);
            }
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return error.InexactConversion;
        }
    }

    // Strict LP violation at `x_lp` via exact 4352-bit `cert.Sum`.
    var viol_sum = cert.Sum{};
    viol_sum.add(-rhs_f64, 1.0);
    for (terms) |t| viol_sum.add(t.coefficient, x_snap[t.variable]);
    if (!viol_sum.valid) {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    }
    const viol = viol_sum.value() orelse {
        if (stats) |s| {
            s.skipped_domain += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.Overflow;
    };
    const norm = @sqrt(norm_sq);
    if (!std.math.isFinite(viol) or !std.math.isFinite(norm) or !(norm > 0.0) or viol <= 1e-6 * (1.0 + @abs(rhs_f64))) {
        if (stats) |s| {
            s.no_violation += 1;
            s.derive_ns +|= guard.observer.elapsed(derive_start);
        }
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.NoViolation;
    }

    const rows_copy = try g.dupe(RowRef, rows);
    var rows_owned = true;
    defer if (rows_owned) g.free(rows_copy);

    var src_clone = try src_snap.clone(g);
    var src_owned = true;
    defer if (src_owned) src_clone.deinit();

    // Record successful work BEFORE verify_start; errors use cached timestamps only.
    if (stats) |s| s.derive_ns +|= elapsed(g_opts, derive_start);
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }

    var proof = ZeroHalfProof{
        .allocator = g,
        .source = src_clone,
        .rows = rows_copy,
        .row_scales = row_scales,
        .adjusts = adjusts,
        .adj_coeffs = adj_coeffs,
        .adj_rhs = adj_rhs,
        .norm_gcd = norm_gcd,
        .int_coeffs = int_coeffs,
        .int_rhs = int_rhs,
        .terms = terms,
        .rhs = rhs_f64,
    };
    src_owned = false;
    rows_owned = false;
    rs_owned = false;
    adj_owned = false;
    ac_owned = false;
    ic_owned = false;
    terms_owned = false;
    var proof_owned = true;
    defer if (proof_owned) proof.deinit();

    const verify_start = stamp(g_opts);
    const ok = proof.verify(&proof.source) catch |err| {
        guard.observer.stop();
        if (stats) |s| s.verify_ns +|= guard.observer.elapsed(verify_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return err;
    };
    if (!ok) {
        guard.observer.stop();
        if (stats) |s| s.verify_ns +|= guard.observer.elapsed(verify_start);
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return error.InvalidZeroHalfProof;
    }

    if (stats) |s| s.verify_ns +|= elapsed(g_opts, verify_start);
    if (!guard.check() or !proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    // ZERO Clock.now calls past this point!
    if (stats) |s| s.compiled += 1;
    proof_owned = false;
    return proof;
}

fn isIgnorableSkip(err: anyerror) bool {
    return switch (err) {
        error.InfiniteRowBound,
        error.UnboundedVariable,
        error.ContinuousVariableActive,
        error.InfeasibleBounds,
        error.EvenRhs,
        error.TimeLimit,
        error.NoViolation,
        error.ZeroCut,
        error.Overflow,
        error.UnrepresentableDyadic,
        error.UnrepresentableFloat,
        error.InexactConversion,
        error.InvalidRational,
        error.DivisionByZero,
        => true,
        else => false,
    };
}

const StagedCut = struct {
    terms: []model.Term,
    rhs: f64,
    efficacy: f64,
    subset_len: usize,
    first_row: usize,
};

fn stagedCutBetter(_: void, a: StagedCut, b: StagedCut) bool {
    if (a.efficacy != b.efficacy) return a.efficacy > b.efficacy;
    if (a.subset_len != b.subset_len) return a.subset_len < b.subset_len;
    if (a.first_row != b.first_row) return a.first_row < b.first_row;
    if (a.terms.len != b.terms.len) return a.terms.len < b.terms.len;
    for (a.terms, b.terms) |u, v| {
        if (u.variable != v.variable) return u.variable < v.variable;
        if (u.coefficient != v.coefficient) return u.coefficient < v.coefficient;
    }
    return a.rhs < b.rhs;
}

fn sameCutRow(a_terms: []const model.Term, a_rhs: f64, b_terms: []const model.Term, b_rhs: f64) bool {
    if (!bitsEq(a_rhs, b_rhs) or a_terms.len != b_terms.len) return false;
    for (a_terms, b_terms) |u, v| {
        if (u.variable != v.variable or !bitsEq(u.coefficient, v.coefficient)) return false;
    }
    return true;
}

fn existsInModel(m: *const model.Model, terms: []const model.Term, rhs: f64) bool {
    for (m.constraints.items) |r| {
        if (!std.math.isFinite(r.lower) and sameCutRow(r.terms, r.upper, terms, rhs)) return true;
    }
    return false;
}

const CandRow = struct {
    ref: RowRef,
    is_equality: bool,
    touches_frac: bool,
    slack: f64,
    rhs_odd_raw: bool,
    odd_vars: []usize,
};

fn candRowBetter(_: void, a: CandRow, b: CandRow) bool {
    if (a.slack != b.slack) return a.slack < b.slack;
    if (a.touches_frac != b.touches_frac) return a.touches_frac;
    if (a.odd_vars.len != b.odd_vars.len) return a.odd_vars.len < b.odd_vars.len;
    if (a.ref.row != b.ref.row) return a.ref.row < b.ref.row;
    return @intFromEnum(a.ref.sign) < @intFromEnum(b.ref.sign);
}

fn rowRefLess(_: void, a: RowRef, b: RowRef) bool {
    return a.row < b.row;
}

inline fn bitPopcount(words: []const u64) usize {
    var total: usize = 0;
    for (words) |w| total += @popCount(w);
    return total;
}

inline fn bitIsZero(words: []const u64) bool {
    for (words) |w| if (w != 0) return false;
    return true;
}

inline fn bitXorInPlace(dst: []u64, src: []const u64) void {
    for (dst, src) |*d, s| d.* ^= s;
}

inline fn bitXorPopcount(a: []const u64, b: []const u64) usize {
    var total: usize = 0;
    for (a, b) |wa, wb| total += @popCount(wa ^ wb);
    return total;
}

fn combSlackSum(words: []const u64, cands: []const CandRow) f64 {
    var total: f64 = 0.0;
    for (words, 0..) |word, w_idx| {
        var bits = word;
        while (bits != 0) {
            const tz: usize = @intCast(@ctz(bits));
            const r = w_idx * 64 + tz;
            if (r < cands.len) total += cands[r].slack;
            bits &= bits - 1;
        }
    }
    return total;
}

fn combXorSlackSum(a: []const u64, b: []const u64, cands: []const CandRow) f64 {
    var total: f64 = 0.0;
    for (a, b, 0..) |wa, wb, w_idx| {
        var bits = wa ^ wb;
        while (bits != 0) {
            const tz: usize = @intCast(@ctz(bits));
            const r = w_idx * 64 + tz;
            if (r < cands.len) total += cands[r].slack;
            bits &= bits - 1;
        }
    }
    return total;
}

/// Atomic batch separator deriving exact-rational `{0, 1/2}` Chvátal–Gomory cuts from `m`
/// at `lp.x`, independently verifying every proof against `m`, and committing up to `limit`
/// highest-efficacy cuts atomically (0 cuts on OOM or source mutation).
pub fn separate(
    m: *model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: *Stats,
) !usize {
    return separateVerifiedOnOriginal(m, m, lp, limit, options, stats);
}

/// Atomic batch separator deriving exact-rational `{0, 1/2}` Chvátal–Gomory cuts via
/// GF(2) Gaussian elimination purely from the ORIGINAL unrelaxed MILP `original_m`,
/// independently verifying every proof via `ZeroHalfProof.verify(original_m)`, evaluating
/// strict LP violation at `lp.x` (from `target_m`), and committing up to `limit`
/// deduplicated highest-efficacy cuts to `target_m` atomically.
pub fn separateVerifiedOnOriginal(
    target_m: *model.Model,
    original_m: *const model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: *Stats,
) !usize {
    if (limit == 0) return 0;
    if (options.clock) |c| {
        if (GuardedClock.upstream(c)) |parent| {
            parent.sync();
            if (parent.mutated) {
                stats.rejected_source += 1;
                return 0;
            }
            if (parent.stopped) {
                stats.stopped_budget += 1;
                return 0;
            }
        }
    }
    const g = target_m.allocator;
    const n = original_m.variables.items.len;
    if (lp.status != .optimal or n == 0 or target_m.variables.items.len != n or lp.x.len != n) {
        stats.rejected_source += 1;
        return 0;
    }
    if (original_m.constraints.items.len == 0) return 0;

    var orig_snap = original_m.clone(g) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer orig_snap.deinit();

    var target_snap = target_m.clone(g) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer target_snap.deinit();

    const x_snap = g.dupe(f64, lp.x) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer g.free(x_snap);

    validateLinearModel(&orig_snap) catch {
        stats.rejected_source += 1;
        return 0;
    };
    validateLinearModel(&target_snap) catch {
        stats.rejected_source += 1;
        return 0;
    };
    for (orig_snap.variables.items, target_snap.variables.items) |ov, tv| {
        if (ov.kind != tv.kind) {
            stats.rejected_source += 1;
            return 0;
        }
    }
    if (!sameModelExact(&target_snap, &lp.source)) {
        stats.rejected_source += 1;
        return 0;
    }
    for (x_snap) |xv| {
        if (!std.math.isFinite(xv)) {
            stats.rejected_source += 1;
            return 0;
        }
    }

    const upstream_parent = if (options.clock) |c| GuardedClock.upstream(c) else null;
    var guard = ClockGuard{
        .orig_snap = &orig_snap,
        .orig_live = original_m,
        .target_snap = &target_snap,
        .target_live = target_m,
        .lp_source = &lp.source,
        .lp_live = lp,
        .x_snap = x_snap,
        .x_live = lp.x,
        .inner = options.clock,
        .observer = ObserverLatch.linkShared(upstream_parent, options.max_time_ns),
    };
    errdefer guard.observer.stop();
    var wrapped = GuardedClock{
        .inner = if (options.clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &guard.observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    var g_opts = options;
    if (options.clock != null) {
        g_opts.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    }
    const batch_start = stamp(g_opts);
    if (!guard.check()) {
        stats.rejected_source += 1;
        return 0;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        stats.stopped_budget += 1;
        return 0;
    }

    // 1. Identify fractional integer/binary variables and per-variable bound parity metadata.
    const is_frac = try g.alloc(bool, n);
    defer g.free(is_frac);
    @memset(is_frac, false);

    const var_delta = try g.alloc(f64, n);
    defer g.free(var_delta);
    @memset(var_delta, model.inf);

    const var_bnd_odd = try g.alloc(bool, n);
    defer g.free(var_bnd_odd);
    @memset(var_bnd_odd, false);

    const var_unbounded = try g.alloc(bool, n);
    defer g.free(var_unbounded);
    @memset(var_unbounded, false);

    var any_frac = false;
    var any_small_frac = false;
    for (orig_snap.variables.items, 0..) |v, j| {
        if (v.kind == .continuous) continue;
        const xv = x_snap[j];
        const dist = @min(xv - @floor(xv), @ceil(xv) - xv);
        if (dist > 1e-6) {
            is_frac[j] = true;
            any_frac = true;
        }
        const eb = effectiveVarBounds(v) catch {
            var_unbounded[j] = true;
            continue;
        };
        if (!eb.has_lo and !eb.has_hi) {
            var_unbounded[j] = true;
            var_delta[j] = model.inf;
            var_bnd_odd[j] = false;
            continue;
        }
        const cost_lo = if (eb.has_lo) @abs(xv - eb.lo_f64) else model.inf;
        const cost_hi = if (eb.has_hi) @abs(eb.hi_f64 - xv) else model.inf;
        if (eb.has_lo and (!eb.has_hi or cost_lo <= cost_hi)) {
            var_delta[j] = cost_lo;
            var_bnd_odd[j] = eb.lo.den == 1 and isOdd(eb.lo.num);
        } else {
            var_delta[j] = cost_hi;
            var_bnd_odd[j] = eb.hi.den == 1 and isOdd(eb.hi.num);
        }
        if (var_delta[j] > 1e-5 and var_delta[j] < 0.25) any_small_frac = true;
    }
    if (!any_frac) return 0;

    // 2. Collect tight/near-tight (`slack < 1`) pure-integer oriented candidate rows from `orig_snap`.
    var cand_rows: std.ArrayList(CandRow) = .empty;
    defer {
        for (cand_rows.items) |cr| g.free(cr.odd_vars);
        cand_rows.deinit(g);
    }

    const row_acc = try g.alloc(R, n);
    defer g.free(row_acc);
    @memset(row_acc, R.zero);

    const row_mark = try g.alloc(usize, n);
    defer g.free(row_mark);
    @memset(row_mark, 0);

    var row_nz: std.ArrayList(usize) = .empty;
    defer row_nz.deinit(g);

    var odd_tmp: std.ArrayList(usize) = .empty;
    defer odd_tmp.deinit(g);

    var rstamp: usize = 0;
    const signs = [_]RowSign{ .upper, .lower };

    for (orig_snap.constraints.items, 0..) |r, r_idx| {
        const is_eq = std.math.isFinite(r.lower) and std.math.isFinite(r.upper) and bitsEq(r.lower, r.upper);
        var best_for_row: ?CandRow = null;
        defer if (best_for_row) |bfr| g.free(bfr.odd_vars);

        for (signs) |sgn| {
            // For equality rows, `.upper` and `.lower` share identical mod-2 parity; keep `.upper`
            // in GF(2) so each row appears at most once, and test flipped orientation on equality subsets.
            if (is_eq and sgn == .lower) continue;
            const raw_b = if (sgn == .upper) r.upper else r.lower;
            if (!std.math.isFinite(raw_b)) continue;

            rstamp += 1;
            const parsed = parseAndScaleOrientedRow(g, &orig_snap, .{ .row = r_idx, .sign = sgn }, row_acc, row_mark, rstamp, &row_nz) catch |err| {
                if (err == error.OutOfMemory) return err;
                continue;
            };
            const scale_u = magnitude(parsed.scale) catch continue;
            if (scale_u == 0 or scale_u > g_opts.max_row_scale) continue;

            var has_cont = false;
            var touches_frac = false;
            var slack_sum = cert.Sum{};
            const rhs_f = (R.init(parsed.rhs_int, 1) catch continue).toF64Exact() catch continue;
            slack_sum.add(rhs_f, 1.0);

            odd_tmp.clearRetainingCapacity();
            var coeff_f_ok = true;
            for (row_nz.items) |j| {
                const aj = row_acc[j];
                if (aj.isZero()) continue;
                if (orig_snap.variables.items[j].kind == .continuous) {
                    has_cont = true;
                    break;
                }
                if (is_frac[j]) touches_frac = true;
                const af = (R.init(aj.num, 1) catch {
                    coeff_f_ok = false;
                    break;
                }).toF64Exact() catch {
                    coeff_f_ok = false;
                    break;
                };
                slack_sum.add(-af, x_snap[j]);
                if (isOdd(aj.num)) try odd_tmp.append(g, j);
            }
            if (has_cont or !coeff_f_ok or !slack_sum.valid) continue;
            const slack = slack_sum.value() orelse continue;
            if (!std.math.isFinite(slack) or slack >= 1.0 - 1e-5) continue;

            const clamped_slack = @max(0.0, slack);
            const rhs_odd_raw = isOdd(parsed.rhs_int);
            if (odd_tmp.items.len == 0 and !rhs_odd_raw) continue;

            if (best_for_row == null or clamped_slack < best_for_row.?.slack) {
                const odd_dup = try g.dupe(usize, odd_tmp.items);
                if (best_for_row) |old| g.free(old.odd_vars);
                best_for_row = .{
                    .ref = .{ .row = r_idx, .sign = sgn },
                    .is_equality = is_eq,
                    .touches_frac = touches_frac,
                    .slack = clamped_slack,
                    .rhs_odd_raw = rhs_odd_raw,
                    .odd_vars = odd_dup,
                };
            }
        }

        if (best_for_row) |chosen| {
            try cand_rows.ensureUnusedCapacity(g, 1);
            cand_rows.appendAssumeCapacity(chosen);
            best_for_row = null;
        }
    }

    if (cand_rows.items.len == 0) return 0;
    std.mem.sort(CandRow, cand_rows.items, {}, candRowBetter);

    const m_cand = @min(cand_rows.items.len, g_opts.max_candidate_rows);
    const cands = cand_rows.items[0..m_cand];
    stats.candidate_rows +|= m_cand;

    var staged: std.ArrayList(StagedCut) = .empty;
    defer {
        for (staged.items) |sc| g.free(sc.terms);
        staged.deinit(g);
    }

    // Track evaluated subset keys (owned sorted `[]RowRef`) to avoid duplicate evaluations across passes.
    var tried_subsets: std.ArrayList([]RowRef) = .empty;
    defer {
        for (tried_subsets.items) |k| g.free(k);
        tried_subsets.deinit(g);
    }

    var sub_opts = g_opts;
    if (sub_opts.max_coeff_mag == null) sub_opts.max_coeff_mag = g_opts.max_separate_coeff;

    const TryHelper = struct {
        fn trySubset(
            alloc: Allocator,
            orig_s: *const model.Model,
            target_s: *const model.Model,
            x_s: []const f64,
            refs_sorted: []const RowRef,
            s_opts: Options,
            st: *Stats,
            tried: *std.ArrayList([]RowRef),
            staged_list: *std.ArrayList(StagedCut),
        ) !void {
            if (refs_sorted.len == 0 or refs_sorted.len > s_opts.max_rows_in_cut) return;
            for (tried.items) |prev| {
                if (prev.len != refs_sorted.len) continue;
                var eq = true;
                for (prev, refs_sorted) |u, v| {
                    if (u.row != v.row or u.sign != v.sign) {
                        eq = false;
                        break;
                    }
                }
                if (eq) return;
            }
            const key_dup = try alloc.dupe(RowRef, refs_sorted);
            var key_owned = true;
            defer if (key_owned) alloc.free(key_dup);
            try tried.append(alloc, key_dup);
            key_owned = false;

            st.odd_subsets_found += 1;

            var proof = deriveSubset(alloc, orig_s, refs_sorted, x_s, s_opts, st) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (isIgnorableSkip(err)) return;
                return err;
            };
            defer proof.deinit();

            var viol_sum = cert.Sum{};
            viol_sum.add(-proof.rhs, 1.0);
            var norm_sq: f64 = 0.0;
            for (proof.terms) |t| {
                viol_sum.add(t.coefficient, x_s[t.variable]);
                norm_sq += t.coefficient * t.coefficient;
            }
            const viol = viol_sum.value() orelse return;
            const norm = @sqrt(norm_sq);
            if (!std.math.isFinite(viol) or !std.math.isFinite(norm) or !(norm > 0.0)) return;
            const eff_score = viol / norm;
            if (!std.math.isFinite(eff_score) or !(eff_score > 0.0)) return;

            if (existsInModel(target_s, proof.terms, proof.rhs)) return;
            for (staged_list.items) |prev| {
                if (sameCutRow(prev.terms, prev.rhs, proof.terms, proof.rhs)) return;
            }

            try staged_list.ensureUnusedCapacity(alloc, 1);
            staged_list.appendAssumeCapacity(.{
                .terms = proof.terms,
                .rhs = proof.rhs,
                .efficacy = eff_score,
                .subset_len = refs_sorted.len,
                .first_row = refs_sorted[0].row,
            });
            proof.terms = &.{};
        }
    };

    // 3. Bit-packed GF(2) Gaussian elimination over active parity columns.
    // Pass 0: eliminate all variables with delta > 1e-5 (strict maximum-violation ~0.5 cuts).
    // Pass 1 (if any 1e-5 < delta < 0.25): eliminate only variables with delta >= 0.25.
    const num_passes: usize = if (any_small_frac) 2 else 1;
    const var_to_col = try g.alloc(usize, n);
    defer g.free(var_to_col);

    const row_words = (m_cand + 63) / 64;
    const comb_buf = try g.alloc(u64, m_cand * row_words);
    defer g.free(comb_buf);

    const rhs_odd = try g.alloc(bool, m_cand);
    defer g.free(rhs_odd);

    const is_pivot = try g.alloc(bool, m_cand);
    defer g.free(is_pivot);

    const tmp_comb = try g.alloc(u64, row_words);
    defer g.free(tmp_comb);

    var subset_refs: std.ArrayList(RowRef) = .empty;
    defer subset_refs.deinit(g);

    var flipped_refs: std.ArrayList(RowRef) = .empty;
    defer flipped_refs.deinit(g);

    var odd_null: std.ArrayList(usize) = .empty;
    defer odd_null.deinit(g);

    var even_null: std.ArrayList(usize) = .empty;
    defer even_null.deinit(g);

    var budget_hit = false;

    pass_loop: for (0..num_passes) |pass| {
        if (!guard.check()) {
            stats.rejected_source += 1;
            return 0;
        }
        if (guard.observer.expired or guard.observer.stopped or GuardedClock.budgetExceeded(g_opts.clock, g_opts.max_time_ns, batch_start)) {
            budget_hit = true;
            break :pass_loop;
        }

        const elim_thresh: f64 = if (pass == 0) 1e-5 else 0.25;
        var n_cols: usize = 0;
        for (orig_snap.variables.items, 0..) |v, j| {
            if (v.kind == .continuous) {
                var_to_col[j] = std.math.maxInt(usize);
                continue;
            }
            if (var_unbounded[j] or var_delta[j] > elim_thresh) {
                var_to_col[j] = n_cols;
                n_cols += 1;
            } else {
                var_to_col[j] = std.math.maxInt(usize);
            }
        }

        stats.gf2_passes += 1;
        const col_words = (n_cols + 63) / 64;
        const parity_buf = try g.alloc(u64, m_cand * @max(@as(usize, 1), col_words));
        defer g.free(parity_buf);
        @memset(parity_buf, 0);
        @memset(comb_buf, 0);
        @memset(is_pivot, false);

        const cw = @max(@as(usize, 1), col_words);
        for (cands, 0..) |cr, i| {
            comb_buf[i * row_words + (i >> 6)] = @as(u64, 1) << @as(u6, @intCast(i & 63));
            var eff_odd = cr.rhs_odd_raw;
            for (cr.odd_vars) |j| {
                const col = var_to_col[j];
                if (col != std.math.maxInt(usize)) {
                    parity_buf[i * cw + (col >> 6)] ^= @as(u64, 1) << @as(u6, @intCast(col & 63));
                } else if (var_bnd_odd[j]) {
                    eff_odd = !eff_odd;
                }
            }
            rhs_odd[i] = eff_odd;
        }

        // Minimum-support GF(2) Gaussian elimination over active columns `0..n_cols`.
        for (0..n_cols) |col| {
            const w_idx = col >> 6;
            const mask = @as(u64, 1) << @as(u6, @intCast(col & 63));
            var piv_opt: ?usize = null;
            var best_pop: usize = std.math.maxInt(usize);
            var best_slk: f64 = model.inf;

            for (0..m_cand) |r| {
                if (is_pivot[r]) continue;
                if ((parity_buf[r * cw + w_idx] & mask) == 0) continue;
                const pop = bitPopcount(comb_buf[r * row_words .. (r + 1) * row_words]);
                const slk = combSlackSum(comb_buf[r * row_words .. (r + 1) * row_words], cands);
                if (piv_opt == null or pop < best_pop or (pop == best_pop and slk < best_slk)) {
                    piv_opt = r;
                    best_pop = pop;
                    best_slk = slk;
                }
            }
            const piv = piv_opt orelse continue;
            is_pivot[piv] = true;

            const piv_p = parity_buf[piv * cw .. (piv + 1) * cw];
            const piv_c = comb_buf[piv * row_words .. (piv + 1) * row_words];
            const piv_odd = rhs_odd[piv];

            for (0..m_cand) |r| {
                if (r == piv) continue;
                if ((parity_buf[r * cw + w_idx] & mask) == 0) continue;
                bitXorInPlace(parity_buf[r * cw .. (r + 1) * cw], piv_p);
                bitXorInPlace(comb_buf[r * row_words .. (r + 1) * row_words], piv_c);
                rhs_odd[r] = rhs_odd[r] != piv_odd;
            }
        }

        // Partition nullspace rows (parity == 0) into odd-RHS generators and even-RHS reducers.
        odd_null.clearRetainingCapacity();
        even_null.clearRetainingCapacity();
        for (0..m_cand) |r| {
            if (is_pivot[r]) continue;
            if (!bitIsZero(parity_buf[r * cw .. (r + 1) * cw])) continue;
            const pop = bitPopcount(comb_buf[r * row_words .. (r + 1) * row_words]);
            if (pop == 0) continue;
            if (rhs_odd[r]) {
                try odd_null.append(g, r);
            } else {
                try even_null.append(g, r);
            }
        }

        // Greedy minimum-support reduction of each odd-RHS generator using even-RHS nullspace rows
        // and pairwise (odd_a ^ odd_b) = even nullspace differences (a != k, b != k).
        const max_pair_odd = @min(odd_null.items.len, @as(usize, 24));
        for (odd_null.items, 0..) |r, k_idx| {
            const rc = comb_buf[r * row_words .. (r + 1) * row_words];
            var cur_pop = bitPopcount(rc);
            var cur_slk = combSlackSum(rc, cands);
            var improved = true;
            var red_iters: usize = 0;
            while (improved and red_iters < 32) : (red_iters += 1) {
                improved = false;
                for (even_null.items) |e_r| {
                    const ec = comb_buf[e_r * row_words .. (e_r + 1) * row_words];
                    const np = bitXorPopcount(rc, ec);
                    if (np == 0) continue;
                    if (np < cur_pop) {
                        bitXorInPlace(rc, ec);
                        cur_pop = np;
                        cur_slk = combSlackSum(rc, cands);
                        improved = true;
                    } else if (np == cur_pop) {
                        const ns = combXorSlackSum(rc, ec, cands);
                        if (ns + 1e-9 < cur_slk) {
                            bitXorInPlace(rc, ec);
                            cur_slk = ns;
                            improved = true;
                        }
                    }
                }
                if (max_pair_odd >= 2) {
                    for (0..max_pair_odd) |ai| {
                        if (ai == k_idx) continue;
                        const ac = comb_buf[odd_null.items[ai] * row_words .. (odd_null.items[ai] + 1) * row_words];
                        for (ai + 1..max_pair_odd) |bi| {
                            if (bi == k_idx) continue;
                            const bc = comb_buf[odd_null.items[bi] * row_words .. (odd_null.items[bi] + 1) * row_words];
                            for (tmp_comb, ac, bc) |*dst, aw, bw| dst.* = aw ^ bw;
                            const np = bitXorPopcount(rc, tmp_comb);
                            if (np == 0) continue;
                            if (np < cur_pop) {
                                bitXorInPlace(rc, tmp_comb);
                                cur_pop = np;
                                cur_slk = combSlackSum(rc, cands);
                                improved = true;
                            } else if (np == cur_pop) {
                                const ns = combXorSlackSum(rc, tmp_comb, cands);
                                if (ns + 1e-9 < cur_slk) {
                                    bitXorInPlace(rc, tmp_comb);
                                    cur_slk = ns;
                                    improved = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Evaluate every reduced odd-RHS generator (and up to 64 bounded odd^even combinations
        // to uncover overlapping minimal odd cycles / blossoms).
        const EvalHelper = struct {
            fn evalComb(
                alloc: Allocator,
                orig_s: *const model.Model,
                target_s: *const model.Model,
                x_s: []const f64,
                c_words: []const u64,
                cand_slice: []const CandRow,
                s_opts: Options,
                st: *Stats,
                tried: *std.ArrayList([]RowRef),
                staged_list: *std.ArrayList(StagedCut),
                s_refs: *std.ArrayList(RowRef),
                f_refs: *std.ArrayList(RowRef),
            ) !void {
                const pop = bitPopcount(c_words);
                if (pop == 0 or pop > s_opts.max_rows_in_cut) return;
                if (combSlackSum(c_words, cand_slice) >= 1.0 - 1e-5) return;

                s_refs.clearRetainingCapacity();
                var all_eq = true;
                for (c_words, 0..) |word, w_idx| {
                    var bits = word;
                    while (bits != 0) {
                        const tz: usize = @intCast(@ctz(bits));
                        const idx = w_idx * 64 + tz;
                        if (idx < cand_slice.len) {
                            try s_refs.append(alloc, cand_slice[idx].ref);
                            if (!cand_slice[idx].is_equality) all_eq = false;
                        }
                        bits &= bits - 1;
                    }
                }
                if (s_refs.items.len == 0) return;
                std.mem.sort(RowRef, s_refs.items, {}, rowRefLess);
                try TryHelper.trySubset(alloc, orig_s, target_s, x_s, s_refs.items, s_opts, st, tried, staged_list);

                // If all rows in the subset are equality rows, also try the flipped orientation
                // (e.g. `-sum <= -b` -> `sum >= ceil(b/2)` on odd-cycle equality systems!).
                if (all_eq) {
                    f_refs.clearRetainingCapacity();
                    for (s_refs.items) |rr| {
                        try f_refs.append(alloc, .{
                            .row = rr.row,
                            .sign = if (rr.sign == .upper) .lower else .upper,
                        });
                    }
                    try TryHelper.trySubset(alloc, orig_s, target_s, x_s, f_refs.items, s_opts, st, tried, staged_list);
                }
            }
        };

        for (odd_null.items) |r| {
            if (guard.observer.expired or guard.observer.stopped or GuardedClock.budgetExceeded(g_opts.clock, g_opts.max_time_ns, batch_start)) {
                budget_hit = true;
                break :pass_loop;
            }
            if (!guard.check()) {
                stats.rejected_source += 1;
                return 0;
            }
            EvalHelper.evalComb(
                g,
                &orig_snap,
                &target_snap,
                x_snap,
                comb_buf[r * row_words .. (r + 1) * row_words],
                cands,
                sub_opts,
                stats,
                &tried_subsets,
                &staged,
                &subset_refs,
                &flipped_refs,
            ) catch |err| switch (err) {
                error.SourceMutated => return 0,
                else => return err,
            };
        }

        // Bounded odd^even combinations to uncover overlapping odd cycles / blossoms.
        var combo_trials: usize = 0;
        combo_loop: for (odd_null.items) |r| {
            const rc = comb_buf[r * row_words .. (r + 1) * row_words];
            for (even_null.items) |e_r| {
                if (combo_trials >= 64) break :combo_loop;
                if (guard.observer.expired or guard.observer.stopped or GuardedClock.budgetExceeded(g_opts.clock, g_opts.max_time_ns, batch_start)) {
                    budget_hit = true;
                    break :pass_loop;
                }
                if (!guard.check()) {
                    stats.rejected_source += 1;
                    return 0;
                }
                const ec = comb_buf[e_r * row_words .. (e_r + 1) * row_words];
                const np = bitXorPopcount(rc, ec);
                if (np == 0 or np > sub_opts.max_rows_in_cut) continue;
                if (combXorSlackSum(rc, ec, cands) >= 1.0 - 1e-5) continue;
                for (tmp_comb, rc, ec) |*dst, a_w, b_w| dst.* = a_w ^ b_w;
                combo_trials += 1;
                EvalHelper.evalComb(
                    g,
                    &orig_snap,
                    &target_snap,
                    x_snap,
                    tmp_comb,
                    cands,
                    sub_opts,
                    stats,
                    &tried_subsets,
                    &staged,
                    &subset_refs,
                    &flipped_refs,
                ) catch |err| switch (err) {
                    error.SourceMutated => return 0,
                    else => return err,
                };
            }
        }
    }

    if (budget_hit) stats.stopped_budget += 1;

    if (staged.items.len > 1) {
        std.mem.sort(StagedCut, staged.items, {}, stagedCutBetter);
    }
    const take = @min(limit, staged.items.len);

    // Reserve capacity BEFORE the final `Clock.now` + source-match check so committing cannot fail or invoke callbacks.
    try target_m.constraints.ensureUnusedCapacity(g, take);
    _ = stamp(g_opts);
    if (!guard.check()) {
        stats.rejected_source += 1;
        return 0;
    }
    if (guard.observer.expired or guard.observer.stopped) {
        if (!budget_hit) stats.stopped_budget += 1;
        return 0;
    }
    // ZERO Clock.now calls past this point!

    for (0..take) |idx| {
        const sc = &staged.items[idx];
        target_m.constraints.appendAssumeCapacity(.{
            .terms = sc.terms,
            .lower = -model.inf,
            .upper = sc.rhs,
        });
        // Single-defer ownership: clear transferred slice so `staged`'s defer frees only unselected tail.
        sc.terms = &.{};
    }
    stats.admitted += take;
    return take;
}
