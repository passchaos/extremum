//! Checked exact-rational 0–1 knapsack cover cut separation, exact sequential
//! cover lifting, and independent proof verification over linear source Models.
//!
//! Built on `rational_basis.Rational` (checked `i128` / `i256` arithmetic):
//! - Converts any bounded-relaxable source row `sum a_j x_j <= U` (`sign = .upper`)
//!   or `-sum a_j x_j <= -L` (`sign = .lower`) to an exact rational 0–1 knapsack
//!   `sum_{i=0}^{k-1} w_i y_i <= c` (`w_i > 0`, `c >= 0`), complementing negative-
//!   coefficient active binary variables (`y_i = 1 - x_j`) and safely relaxing
//!   fixed-binary, integer, or continuous variables using their exact finite
//!   lower/upper bounds ONLY when strictly valid (skipping cleanly if any
//!   non-active variable lacks the required finite bound or overflows `i128`).
//! - Separates violated minimal covers `C` (`sum_{i in C} w_i > c` and
//!   `sum_{i in C \ {r}} w_i <= c` for every `r in C`) in exact arithmetic.
//! - Optionally lifts non-cover variables `i notin C` sequentially via exact
//!   0–1 knapsack optimization (`alpha_i = |C| - 1 - z_i*`), verified
//!   independently by an allocation-bounded exact feasibility certificate inside
//!   `CoverProof.verify`.
//! - Maps back to exact integer source-coordinate inequality `sum g_j x_j <= rhs`,
//!   verifies lossless binary64 representation of every nonzero term and RHS
//!   (plus exact canonical shift representability when all lower bounds are
//!   finite), and commits staged cuts atomically after `Clock.now` source-match
//!   checks (`error.SourceMutated`).
const std = @import("std");
const model = @import("model.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

/// Optional timing observer. Must preserve borrowed input lifetimes, allocator
/// identity, and Model ownership invariants, and must not mutate inputs.
/// Value-level source changes during observations are detected after the final
/// callback and fail closed (`error.SourceMutated` in `deriveRow`, or atomic
/// zero-cut discard in `separate`).
pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub const RowSign = enum {
    /// Derived from `row.upper` (`+1 * sum a_j x_j <= row.upper`).
    upper,
    /// Derived from `row.lower` (`-1 * sum a_j x_j <= -row.lower`).
    lower,
};

pub const Options = struct {
    lift: bool = true,
    max_lift_items: usize = 20,
    max_cuts_per_round: usize = 8,
    max_total_cuts: usize = 64,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    rounds: usize = 0,
    stopped_budget: usize = 0,
    rows_scanned: usize = 0,
    knapsacks_formed: usize = 0,
    covers_found: usize = 0,
    lifted_variables: usize = 0,
    compiled: usize = 0,
    admitted: usize = 0,
    no_violation: usize = 0,
    skipped_unbounded: usize = 0,
    skipped_domain: usize = 0,
    skipped_float: usize = 0,
    rejected_source: usize = 0,
    max_cover_size: usize = 0,
    max_num_bits: usize = 0,
    max_den_bits: usize = 0,
    derive_ns: u64 = 0,
    verify_ns: u64 = 0,
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

fn budgetExceeded(o: Options, start: i128) bool {
    return GuardedClock.budgetExceeded(o.clock, o.max_time_ns, start);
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

fn rationalLess(a: R, b: R) bool {
    const lhs: i256 = @as(i256, a.num) * @as(i256, b.den);
    const rhs: i256 = @as(i256, b.num) * @as(i256, a.den);
    return lhs < rhs;
}

fn rationalLessEq(a: R, b: R) bool {
    return !rationalLess(b, a);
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

/// Self-contained certificate of a (minimal + optionally sequentially lifted)
/// 0–1 knapsack cover cut `sum_{t in terms} t.coefficient * x_{t.variable} <= rhs`
/// derived from `source_row` (`sign` = `.upper` or `.lower`) of a linear `Model`.
pub const CoverProof = struct {
    allocator: Allocator,
    source: model.Model,
    source_row: usize,
    sign: RowSign,
    binary_vars: []usize,
    complemented: []bool,
    weights: []R,
    capacity: R,
    cover_vars: []usize,
    lift_order: []usize,
    lifted_coeffs: []i128,
    source_coeffs: []i128,
    exact_rhs: i128,
    terms: []model.Term,
    rhs: f64,

    pub fn deinit(p: *CoverProof) void {
        p.source.deinit();
        p.allocator.free(p.binary_vars);
        p.allocator.free(p.complemented);
        p.allocator.free(p.weights);
        p.allocator.free(p.cover_vars);
        p.allocator.free(p.lift_order);
        p.allocator.free(p.lifted_coeffs);
        p.allocator.free(p.source_coeffs);
        p.allocator.free(p.terms);
        p.* = undefined;
    }

    pub fn matches(p: *const CoverProof, m: *const model.Model) bool {
        return sameModel(&p.source, m);
    }

    /// Independently re-verifies in checked exact arithmetic (`Rational` / `i256`):
    /// 1. `source` matches `m` and is a valid linear model;
    /// 2. `source_row` and `sign` transform soundly via exact variable-bound
    ///    relaxation and binary complementation into `sum_i weights[i] * y_i <= capacity`
    ///    with `weights[i] > 0` and `capacity >= 0`;
    /// 3. `cover_vars` is a strictly minimal cover: `sum_{j in C} w_j > capacity`
    ///    and `sum_{j in C \ {u}} w_j <= capacity` for every `u in C`;
    /// 4. Every lifted coefficient `lifted_coeffs` is non-negative, equals `1` on
    ///    `cover_vars`, `0` outside `cover_vars union lift_order`, and for every
    ///    sequentially lifted item `u = lift_order[p]` satisfies
    ///    `alpha_u + max_{S: w(S) <= capacity - w_u} alpha(S) <= |C| - 1` by exact
    ///    subset verification over active prefix items;
    /// 5. Un-complementing `y_i = 1 - x_j` produces `source_coeffs` and `exact_rhs`,
    ///    and every stored `terms` / `rhs` binary64 value converts losslessly back
    ///    to those exact integers without dropping any nonzero coefficient.
    pub fn verify(p: *const CoverProof, m: *const model.Model) !bool {
        if (!p.matches(m)) return false;
        validateLinearModel(m) catch return false;
        const n = m.variables.items.len;
        if (p.source_row >= m.constraints.items.len) return false;
        const row = m.constraints.items[p.source_row];
        const k = p.binary_vars.len;
        if (k == 0 or p.complemented.len != k or p.weights.len != k or p.lifted_coeffs.len != k or p.source_coeffs.len != n) return false;
        if (!p.capacity.valid() or p.capacity.num < 0) return false;
        if (p.cover_vars.len == 0 or p.cover_vars.len > k) return false;

        // Verify strictly increasing unique `binary_vars` and strictly positive weights.
        for (p.binary_vars, p.complemented, p.weights, 0..) |vj, _, w, idx| {
            if (vj >= n or (idx > 0 and vj <= p.binary_vars[idx - 1])) return false;
            if (!w.valid() or w.num <= 0) return false;
            const mv = m.variables.items[vj];
            if (mv.kind != .binary) return false;
            // Active binary variable must permit BOTH 0 and 1 in its domain (after binary [0,1] clamp).
            if (mv.lower > 0 or mv.upper < 1) return false;
        }

        // Reconstruct the exact 0-1 knapsack from `row` and `sign` and compare term-by-term.
        const raw_bound = if (p.sign == .upper) row.upper else row.lower;
        if (!std.math.isFinite(raw_bound)) return false;
        var expected_cap = try R.fromF64(raw_bound);
        if (p.sign == .lower) expected_cap = try expected_cap.neg();

        // Check row terms are sorted/unique or map each row term cleanly:
        for (row.terms, 0..) |t, ti| {
            if (t.variable >= n or (ti > 0 and t.variable <= row.terms[ti - 1].variable)) return false;
        }

        var bin_cursor: usize = 0;
        for (row.terms) |t| {
            var a = try R.fromF64(t.coefficient);
            if (p.sign == .lower) a = try a.neg();
            if (a.isZero()) continue;

            const vj = t.variable;
            const mv = m.variables.items[vj];
            const is_active_bin = mv.kind == .binary and mv.lower <= 0 and mv.upper >= 1;
            if (is_active_bin) {
                if (bin_cursor >= k or p.binary_vars[bin_cursor] != vj) return false;
                if (a.num > 0) {
                    if (p.complemented[bin_cursor]) return false;
                    if (!try p.weights[bin_cursor].eql(a)) return false;
                } else {
                    if (!p.complemented[bin_cursor]) return false;
                    const neg_a = try a.neg();
                    if (!try p.weights[bin_cursor].eql(neg_a)) return false;
                    // a * x_j = (-a) * (1 - x_j) + a => subtract a (add -a = |a|) to RHS:
                    expected_cap = try expected_cap.add(neg_a);
                }
                bin_cursor += 1;
            } else {
                // Non-active variable (continuous, general integer, or fixed binary):
                // To relax `a * x_j + rest <= rhs` soundly, we subtract the MINIMUM possible
                // value of `a * x_j` over `x_j`'s valid domain!
                var eff_lo = mv.lower;
                var eff_hi = mv.upper;
                if (mv.kind == .binary) {
                    eff_lo = @max(0, eff_lo);
                    eff_hi = @min(1, eff_hi);
                }
                if (mv.kind != .continuous) {
                    if (std.math.isFinite(eff_lo)) eff_lo = @ceil(eff_lo);
                    if (std.math.isFinite(eff_hi)) eff_hi = @floor(eff_hi);
                }
                if (std.math.isFinite(eff_lo) and std.math.isFinite(eff_hi) and eff_lo > eff_hi) return false;
                const bound_val = if (a.num > 0) eff_lo else eff_hi;
                if (!std.math.isFinite(bound_val)) return false;
                const b_q = try R.fromF64(bound_val);
                expected_cap = try expected_cap.sub(try a.mul(b_q));
            }
        }
        if (bin_cursor != k) return false;
        if (!try expected_cap.eql(p.capacity)) return false;

        // Verify `cover_vars`: indices into `0..k`, unique, sorted, minimal cover!
        var cover_sum = R.zero;
        for (p.cover_vars, 0..) |ci, pos| {
            if (ci >= k or (pos > 0 and ci <= p.cover_vars[pos - 1])) return false;
            cover_sum = try cover_sum.add(p.weights[ci]);
        }
        // Strict excess: sum_{ci in C} w[ci] > capacity!
        if (!rationalLess(p.capacity, cover_sum)) return false;
        // Minimality: removing ANY single element of C drops sum <= capacity!
        for (p.cover_vars) |ci| {
            const without = try cover_sum.sub(p.weights[ci]);
            if (!rationalLessEq(without, p.capacity)) return false;
        }

        // Verify lifted coefficients!
        // Note: for a singleton minimal cover (`|C| == 1`), `cover_rhs = 0`, while the
        // cover member `ci in C` has `lifted_coeffs[ci] == 1` (`1 * y_ci <= 0`) and every
        // non-cover variable has `0 <= lifted_coeffs[idx] <= cover_rhs` (`== 0` when `|C| == 1`).
        const cover_rhs: i128 = @intCast(p.cover_vars.len - 1);
        for (p.lifted_coeffs) |lc| {
            if (lc < 0) return false;
        }
        // Track membership: 0 = untouched, 1 = in cover C, 2 = in lift_order
        var state_buf: [64]u8 = @splat(0);
        var heap_state: ?[]u8 = null;
        defer if (heap_state) |hs| p.allocator.free(hs);
        const state: []u8 = if (k <= state_buf.len) state_buf[0..k] else blk: {
            const s = try p.allocator.alloc(u8, k);
            @memset(s, 0);
            heap_state = s;
            break :blk s;
        };

        for (p.cover_vars) |ci| {
            state[ci] = 1;
            if (p.lifted_coeffs[ci] != 1) return false;
        }
        if (p.lift_order.len > 24) return false; // hard cap keeps independent subset replay fast!
        for (p.lift_order) |li| {
            if (li >= k or state[li] != 0) return false;
            if (p.lifted_coeffs[li] > cover_rhs) return false;
            state[li] = 2;
        }
        for (0..k) |idx| {
            if (state[idx] == 0 and p.lifted_coeffs[idx] != 0) return false;
        }

        // Sequential lifting soundness verification:
        // At step `step` lifting `u = lift_order[step]`:
        // If `lifted_coeffs[u] > 0`, let `rem_cap = capacity - weights[u]`.
        // Note: if `rem_cap < 0` (`weights[u] > capacity`), `y_u = 1` is impossible in any
        // feasible 0-1 knapsack solution, so `max = 0` and `alpha_u <= |C| - 1` is valid!
        // When `rem_cap >= 0`, for EVERY subset of active items (`cover_vars` + `lift_order[0..step]`)
        // whose weight sum <= `rem_cap`, the sum of `lifted_coeffs` + `lifted_coeffs[u]` MUST be `<= |C| - 1`!
        for (p.lift_order, 0..) |u, step| {
            const alpha_u = p.lifted_coeffs[u];
            if (alpha_u == 0) continue;
            if (rationalLess(p.capacity, p.weights[u])) {
                // y_u = 1 alone exceeds capacity => z_u* = -inf, any alpha_u <= |C| - 1 is valid!
                continue;
            }
            const rem_cap = try p.capacity.sub(p.weights[u]);
            const max_prev = try exactMaxKnapsackValue(
                p.weights,
                p.lifted_coeffs,
                p.cover_vars,
                p.lift_order[0..step],
                rem_cap,
            );
            const sum_ov = @addWithOverflow(alpha_u, max_prev);
            if (sum_ov[1] != 0 or sum_ov[0] > cover_rhs) return false;
        }

        // Verify source-coordinate un-complementation:
        // Start from `sum_{i=0}^{k-1} alpha_i * y_i <= |C| - 1`:
        // - if `!complemented[i]`: `y_i = x_{vj}` => `g_{vj} = +alpha_i`, rhs unchanged
        // - if `complemented[i]`: `y_i = 1 - x_{vj}` => `alpha_i * (1 - x_{vj}) = -alpha_i * x_{vj} + alpha_i`
        //   => `g_{vj} = -alpha_i`, `rhs -= alpha_i`!
        var expected_rhs: i128 = cover_rhs;
        var cursor: usize = 0;
        for (0..n) |j| {
            var exp_g: i128 = 0;
            if (cursor < k and p.binary_vars[cursor] == j) {
                const alpha = p.lifted_coeffs[cursor];
                if (p.complemented[cursor]) {
                    exp_g = -alpha;
                    const sub_ov = @subWithOverflow(expected_rhs, alpha);
                    if (sub_ov[1] != 0) return false;
                    expected_rhs = sub_ov[0];
                } else {
                    exp_g = alpha;
                }
                cursor += 1;
            }
            if (p.source_coeffs[j] != exp_g) return false;
        }
        if (p.exact_rhs != expected_rhs) return false;

        // Verify stored binary64 `terms` and `rhs` match `source_coeffs` and `exact_rhs` losslessly!
        const rhs_q = try R.init(p.exact_rhs, 1);
        if (!std.math.isFinite(p.rhs) or !try (try R.fromF64(p.rhs)).eql(rhs_q)) return false;

        var t_cursor: usize = 0;
        for (p.source_coeffs, 0..) |g_j, j| if (g_j != 0) {
            if (t_cursor >= p.terms.len or p.terms[t_cursor].variable != j) return false;
            const cf = p.terms[t_cursor].coefficient;
            if (!std.math.isFinite(cf)) return false;
            if (!try (try R.fromF64(cf)).eql(try R.init(g_j, 1))) return false;
            t_cursor += 1;
        };
        if (t_cursor != p.terms.len or p.terms.len == 0) return false;

        // If all variables in `m` have finite lower bounds, also verify exact canonical shift
        // representability (matching `exact_gmi`'s source-equivalence barrier so downstream
        // exact GMI / dual canonicalization remains exact!).
        var all_finite_lo = true;
        for (m.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
            all_finite_lo = false;
            break;
        };
        if (all_finite_lo) {
            var shifted = cert.Sum{};
            shifted.add(p.rhs, 1);
            for (p.terms) |t| shifted.add(-t.coefficient, m.variables.items[t.variable].lower);
            if (shifted.exactValue() == null) return false;
        }
        return true;
    }
};

/// Exact branch-and-bound / subset solver computing
/// `max { sum_{i in S} alpha[i] : S subseteq (cover_vars union lifted_prefix), sum_{i in S} w[i] <= cap }`,
/// where every `i in cover_vars` has `alpha[i] = 1` and `w[i] > 0`, and `lifted_prefix.len <= 24`.
///
/// Key structural optimization:
/// All items in `cover_vars` have identical profit `alpha = 1`! Therefore, for ANY choice of
/// subset on `lifted_prefix` (at most `2^max_lift_items`, pruned aggressively by remaining
/// capacity and optimistic upper bound), the optimal completion using `cover_vars` is PROVABLY
/// the greedy choice sorting `cover_vars` by ascending weight `w[i]`!
/// Thus `cover_vars` can have arbitrary size (e.g. 50 or 200 items) while the search branches
/// ONLY over `lifted_prefix` (`<= max_lift_items`, default `<= 20`)!
fn exactMaxKnapsackValue(
    weights: []const R,
    lifted_coeffs: []const i128,
    cover_vars: []const usize,
    lifted_prefix: []const usize,
    cap: R,
) !i128 {
    if (cap.num < 0) return 0;

    // Sort `cover_vars` indices by ascending weight into a small stack buffer (or fallback scan if > 128).
    var sorted_cover_buf: [128]usize = undefined;
    const use_sorted = cover_vars.len <= sorted_cover_buf.len;
    if (use_sorted) {
        @memcpy(sorted_cover_buf[0..cover_vars.len], cover_vars);
        const slice = sorted_cover_buf[0..cover_vars.len];
        var i: usize = 1;
        while (i < slice.len) : (i += 1) {
            const key = slice[i];
            var j = i;
            while (j > 0 and rationalLess(weights[key], weights[slice[j - 1]])) : (j -= 1) {
                slice[j] = slice[j - 1];
            }
            slice[j] = key;
        }
    }

    // Filter `lifted_prefix` to only items with `alpha > 0` and `weight <= cap`.
    var active_lifted: [24]usize = undefined;
    var n_lift: usize = 0;
    var suffix_profit: [25]i128 = @splat(0);
    for (lifted_prefix) |idx| {
        if (lifted_coeffs[idx] > 0 and rationalLessEq(weights[idx], cap)) {
            if (n_lift >= active_lifted.len) return error.DimensionLimit;
            active_lifted[n_lift] = idx;
            n_lift += 1;
        }
    }
    var idx_rev = n_lift;
    while (idx_rev > 0) {
        idx_rev -= 1;
        const add_ov = @addWithOverflow(suffix_profit[idx_rev + 1], lifted_coeffs[active_lifted[idx_rev]]);
        if (add_ov[1] != 0) return error.Overflow;
        suffix_profit[idx_rev] = add_ov[0];
    }

    const cover_len_i128: i128 = @intCast(cover_vars.len);

    const Helper = struct {
        weights: []const R,
        coeffs: []const i128,
        cover_all: []const usize,
        sorted_cover: ?[]const usize,
        active_lifted: []const usize,
        suffix_profit: []const i128,
        cover_max: i128,
        best: i128 = 0,

        fn greedyCoverCount(self: *const @This(), rem: R) !i128 {
            var left = rem;
            var cnt: i128 = 0;
            if (self.sorted_cover) |sc| {
                for (sc) |ci| {
                    if (rationalLessEq(self.weights[ci], left)) {
                        left = try left.sub(self.weights[ci]);
                        cnt += 1;
                    } else break;
                }
                return cnt;
            }
            // Fallback for >128 cover items: repeated minimum unused selection.
            var used_mask: u256 = 0;
            if (self.cover_all.len > 256) return error.DimensionLimit;
            while (true) {
                var best_pos: ?usize = null;
                for (self.cover_all, 0..) |ci, pos| {
                    if ((used_mask >> @as(u8, @intCast(pos))) & 1 != 0) continue;
                    if (!rationalLessEq(self.weights[ci], left)) continue;
                    if (best_pos == null or rationalLess(self.weights[ci], self.weights[self.cover_all[best_pos.?]])) {
                        best_pos = pos;
                    }
                }
                const p = best_pos orelse break;
                used_mask |= (@as(u256, 1) << @as(u8, @intCast(p)));
                left = try left.sub(self.weights[self.cover_all[p]]);
                cnt += 1;
            }
            return cnt;
        }

        fn dfs(self: *@This(), pos: usize, rem: R, cur_profit: i128) anyerror!void {
            // Optimistic upper bound: cur_profit + suffix_profit[pos] + cover_max
            const ub1 = @addWithOverflow(cur_profit, self.suffix_profit[pos]);
            if (ub1[1] != 0) return error.Overflow;
            const ub2 = @addWithOverflow(ub1[0], self.cover_max);
            if (ub2[1] != 0) return error.Overflow;
            if (ub2[0] <= self.best) return;

            if (pos == self.active_lifted.len) {
                const c_cnt = try self.greedyCoverCount(rem);
                const total = @addWithOverflow(cur_profit, c_cnt);
                if (total[1] != 0) return error.Overflow;
                if (total[0] > self.best) self.best = total[0];
                return;
            }

            const item = self.active_lifted[pos];
            if (rationalLessEq(self.weights[item], rem)) {
                const next_rem = try rem.sub(self.weights[item]);
                const next_prof = @addWithOverflow(cur_profit, self.coeffs[item]);
                if (next_prof[1] != 0) return error.Overflow;
                try self.dfs(pos + 1, next_rem, next_prof[0]);
            }
            try self.dfs(pos + 1, rem, cur_profit);
        }
    };

    var helper = Helper{
        .weights = weights,
        .coeffs = lifted_coeffs,
        .cover_all = cover_vars,
        .sorted_cover = if (use_sorted) sorted_cover_buf[0..cover_vars.len] else null,
        .active_lifted = active_lifted[0..n_lift],
        .suffix_profit = suffix_profit[0 .. n_lift + 1],
        .cover_max = cover_len_i128,
    };
    try helper.dfs(0, cap, 0);
    return helper.best;
}

const KnapsackRow = struct {
    allocator: Allocator,
    binary_vars: []usize,
    complemented: []bool,
    weights: []R,
    capacity: R,

    fn deinit(kr: *KnapsackRow) void {
        kr.allocator.free(kr.binary_vars);
        kr.allocator.free(kr.complemented);
        kr.allocator.free(kr.weights);
        kr.* = undefined;
    }
};

fn extractKnapsackRow(
    g: Allocator,
    source: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    stats: ?*Stats,
) !KnapsackRow {
    try validateLinearModel(source);
    if (row_idx >= source.constraints.items.len) return error.InvalidRow;
    const row = source.constraints.items[row_idx];
    const raw_bound = if (sign == .upper) row.upper else row.lower;
    if (!std.math.isFinite(raw_bound)) return error.InfiniteRowBound;

    var cap = try R.fromF64(raw_bound);
    if (sign == .lower) cap = try cap.neg();
    noteRational(stats, cap);

    var bin_vars: std.ArrayList(usize) = .empty;
    errdefer bin_vars.deinit(g);
    var comp_flags: std.ArrayList(bool) = .empty;
    errdefer comp_flags.deinit(g);
    var weights: std.ArrayList(R) = .empty;
    errdefer weights.deinit(g);

    for (row.terms, 0..) |t, ti| {
        if (ti > 0 and t.variable <= row.terms[ti - 1].variable) return error.InvalidTerm;
        var a = try R.fromF64(t.coefficient);
        if (sign == .lower) a = try a.neg();
        if (a.isZero()) continue;
        noteRational(stats, a);

        const vj = t.variable;
        const mv = source.variables.items[vj];
        const is_active_bin = mv.kind == .binary and mv.lower <= 0 and mv.upper >= 1;
        if (is_active_bin) {
            try bin_vars.append(g, vj);
            if (a.num > 0) {
                try comp_flags.append(g, false);
                try weights.append(g, a);
            } else {
                const neg_a = try a.neg();
                try comp_flags.append(g, true);
                try weights.append(g, neg_a);
                cap = try cap.add(neg_a);
            }
        } else {
            var eff_lo = mv.lower;
            var eff_hi = mv.upper;
            if (mv.kind == .binary) {
                eff_lo = @max(0, eff_lo);
                eff_hi = @min(1, eff_hi);
            }
            if (mv.kind != .continuous) {
                if (std.math.isFinite(eff_lo)) eff_lo = @ceil(eff_lo);
                if (std.math.isFinite(eff_hi)) eff_hi = @floor(eff_hi);
            }
            if (std.math.isFinite(eff_lo) and std.math.isFinite(eff_hi) and eff_lo > eff_hi) return error.InfeasibleBounds;
            const bound_val = if (a.num > 0) eff_lo else eff_hi;
            if (!std.math.isFinite(bound_val)) return error.UnboundedNonBinary;
            const b_q = try R.fromF64(bound_val);
            cap = try cap.sub(try a.mul(b_q));
        }
        noteRational(stats, cap);
    }

    if (bin_vars.items.len == 0) return error.NoActiveBinaries;
    if (cap.num < 0) return error.NegativeCapacity;

    const bv = try bin_vars.toOwnedSlice(g);
    errdefer g.free(bv);
    const cf = try comp_flags.toOwnedSlice(g);
    errdefer g.free(cf);
    const wt = try weights.toOwnedSlice(g);
    return .{
        .allocator = g,
        .binary_vars = bv,
        .complemented = cf,
        .weights = wt,
        .capacity = cap,
    };
}

/// Separate and compile a verified `CoverProof` from a single `(row_idx, sign)`
/// on `m` at fractional LP point `x_lp` (length `m.variables.items.len`).
/// Fails closed on non-linear models, infinite non-binary relaxation bounds,
/// `i128` overflow, no minimal cover / no LP violation, inexact `f64` storage,
/// or `Clock.now` source drift (`error.SourceMutated`).
pub fn deriveRow(
    g: Allocator,
    m: *const model.Model,
    row_idx: usize,
    sign: RowSign,
    x_lp: []const f64,
    options: Options,
    stats: ?*Stats,
) !CoverProof {
    if (GuardedClock.upstreamMutated(options.clock)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        if (stats) |s| s.stopped_budget += 1;
        return error.TimeLimit;
    }
    if (stats) |s| s.rows_scanned += 1;
    var source = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    errdefer source.deinit();

    const start = stamp(options);
    validateLinearModel(&source) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return err;
    };
    if (x_lp.len != source.variables.items.len) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.DimensionMismatch;
    }
    for (x_lp) |xv| if (!std.math.isFinite(xv)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.rejected_source += 1;
        }
        return error.InvalidPoint;
    };

    var kr = extractKnapsackRow(g, &source, row_idx, sign, stats) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            switch (err) {
                error.UnboundedNonBinary, error.InfiniteRowBound, error.NoActiveBinaries => s.skipped_unbounded += 1,
                error.Overflow, error.UnrepresentableDyadic, error.NegativeCapacity, error.InfeasibleBounds => s.skipped_domain += 1,
                else => {},
            }
        }
        return err;
    };
    var kr_owned = true;
    errdefer if (kr_owned) kr.deinit();

    if (stats) |s| s.knapsacks_formed += 1;
    const k = kr.binary_vars.len;

    // Transformed LP values y_star[i] in [0, 1] (clamped strictly for heuristic cover separation only).
    const y_star = g.alloc(f64, k) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(y_star);
    for (kr.binary_vars, kr.complemented, y_star) |vj, comp, *dst| {
        const raw = if (comp) 1.0 - x_lp[vj] else x_lp[vj];
        dst.* = @min(1.0, @max(0.0, raw));
    }

    // Order binary items deterministically to separate a violated cover of `sum (1 - y_i*) < 1`:
    // Primary: descending `y_star[i]` (equivalently ascending `1 - y_star[i]`);
    // Secondary on exact ties: descending weight `kr.weights[i]`;
    // Tertiary: ascending index `i`.
    const order = g.alloc(usize, k) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(order);
    for (order, 0..) |*o, idx| o.* = idx;

    const SortCtx = struct {
        y: []const f64,
        w: []const R,
        fn less(ctx: @This(), a: usize, b: usize) bool {
            if (ctx.y[a] != ctx.y[b]) return ctx.y[a] > ctx.y[b];
            if (rationalLess(ctx.w[b], ctx.w[a])) return true;
            if (rationalLess(ctx.w[a], ctx.w[b])) return false;
            return a < b;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .y = y_star, .w = kr.weights }, SortCtx.less);

    const in_cover = g.alloc(bool, k) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    defer g.free(in_cover);
    @memset(in_cover, false);

    var cover_sum = R.zero;
    var exceeded = false;
    for (order) |idx| {
        const next_sum = cover_sum.add(kr.weights[idx]) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        cover_sum = next_sum;
        in_cover[idx] = true;
        if (rationalLess(kr.capacity, cover_sum)) {
            exceeded = true;
            break;
        }
    }
    if (!exceeded) {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return error.NoCover;
    }

    // Minimalize `in_cover` in a single reverse scan of `order` (visiting lowest `y_star` items first
    // so the highest `y_star` items remain in `C`). Because all `kr.weights[idx] > 0`, `cover_sum` only
    // decreases monotonically during this scan, so any item whose removal already dropped `cover_sum`
    // to `<= kr.capacity` remains strictly necessary after later removals.
    var rev = order.len;
    while (rev > 0) {
        rev -= 1;
        const idx = order[rev];
        if (!in_cover[idx]) continue;
        const reduced = cover_sum.sub(kr.weights[idx]) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        if (rationalLess(kr.capacity, reduced)) {
            cover_sum = reduced;
            in_cover[idx] = false;
        }
    }

    var cover_count: usize = 0;
    for (in_cover) |flag| if (flag) {
        cover_count += 1;
    };
    if (cover_count == 0) {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return error.NoCover;
    }
    if (stats) |s| {
        s.covers_found += 1;
        s.max_cover_size = @max(s.max_cover_size, cover_count);
    }

    var slices_owned = true;
    const cover_vars = g.alloc(usize, cover_count) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(cover_vars);
    {
        var pos: usize = 0;
        for (0..k) |idx| if (in_cover[idx]) {
            cover_vars[pos] = idx;
            pos += 1;
        };
    }

    const lifted_coeffs = g.alloc(i128, k) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(lifted_coeffs);
    @memset(lifted_coeffs, 0);
    for (cover_vars) |ci| lifted_coeffs[ci] = 1;

    var lift_list: std.ArrayList(usize) = .empty;
    errdefer lift_list.deinit(g);

    const cover_rhs: i128 = @intCast(cover_count - 1);
    if (options.lift and cover_rhs > 0 and options.max_lift_items > 0) {
        const cap_lift = @min(options.max_lift_items, 24);
        // Lift non-cover variables in descending `y_star` order (`order` already sorted by descending `y_star`!).
        for (order) |idx| {
            if (in_cover[idx]) continue;
            if (lift_list.items.len >= cap_lift) break;
            if (rationalLess(kr.capacity, kr.weights[idx])) {
                // Weight alone exceeds capacity => y_idx = 1 is infeasible => alpha_idx = |C| - 1!
                lifted_coeffs[idx] = cover_rhs;
                lift_list.append(g, idx) catch |err| {
                    if (stats) |s| s.derive_ns +|= elapsed(options, start);
                    return err;
                };
                if (stats) |s| s.lifted_variables += 1;
                continue;
            }
            const rem_cap = kr.capacity.sub(kr.weights[idx]) catch {
                if (stats) |s| s.skipped_domain += 1;
                continue;
            };
            const z_opt = exactMaxKnapsackValue(
                kr.weights,
                lifted_coeffs,
                cover_vars,
                lift_list.items,
                rem_cap,
            ) catch {
                if (stats) |s| s.skipped_domain += 1;
                continue;
            };
            const alpha = cover_rhs - z_opt;
            if (alpha > 0) {
                lifted_coeffs[idx] = alpha;
                lift_list.append(g, idx) catch |err| {
                    if (stats) |s| s.derive_ns +|= elapsed(options, start);
                    return err;
                };
                if (stats) |s| s.lifted_variables += 1;
            }
        }
    }

    const lift_order = lift_list.toOwnedSlice(g) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(lift_order);

    // Map back to source coordinates: `sum_j source_coeffs[j] * x_j <= exact_rhs`
    const n = source.variables.items.len;
    const source_coeffs = g.alloc(i128, n) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(source_coeffs);
    @memset(source_coeffs, 0);

    var exact_rhs: i128 = cover_rhs;
    for (kr.binary_vars, kr.complemented, lifted_coeffs) |vj, comp, alpha| {
        if (alpha == 0) continue;
        if (comp) {
            source_coeffs[vj] = -alpha;
            const sub_ov = @subWithOverflow(exact_rhs, alpha);
            if (sub_ov[1] != 0) {
                if (stats) |s| {
                    s.derive_ns +|= elapsed(options, start);
                    s.skipped_domain += 1;
                }
                return error.Overflow;
            }
            exact_rhs = sub_ov[0];
        } else {
            source_coeffs[vj] = alpha;
        }
    }

    // Build exact binary64 stored terms (`sum t.coefficient * x_t.variable <= rhs`).
    var term_list: std.ArrayList(model.Term) = .empty;
    defer term_list.deinit(g);
    for (source_coeffs, 0..) |g_j, j| if (g_j != 0) {
        const q_g = R.init(g_j, 1) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_domain += 1;
            }
            return err;
        };
        const f_val = q_g.toF64Exact() catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_float += 1;
            }
            return err;
        };
        const rt = R.fromF64(f_val) catch |err| {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_float += 1;
            }
            return err;
        };
        if (!(rt.eql(q_g) catch false)) {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_float += 1;
            }
            return error.InexactConversion;
        }
        term_list.append(g, .{ .variable = j, .coefficient = f_val }) catch |err| {
            if (stats) |s| s.derive_ns +|= elapsed(options, start);
            return err;
        };
    };

    const rhs_q = R.init(exact_rhs, 1) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_domain += 1;
        }
        return err;
    };
    const rhs_f64 = rhs_q.toF64Exact() catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_float += 1;
        }
        return err;
    };
    const rhs_rt = R.fromF64(rhs_f64) catch |err| {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_float += 1;
        }
        return err;
    };
    if (!(rhs_rt.eql(rhs_q) catch false)) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.skipped_float += 1;
        }
        return error.InexactConversion;
    }

    // Check exact canonical shift representability when all lower bounds are finite.
    var all_finite_lo = true;
    for (source.variables.items) |mv| if (!std.math.isFinite(mv.lower)) {
        all_finite_lo = false;
        break;
    };
    if (all_finite_lo) {
        var shifted = cert.Sum{};
        shifted.add(rhs_f64, 1);
        for (term_list.items) |t| shifted.add(-t.coefficient, source.variables.items[t.variable].lower);
        if (shifted.exactValue() == null) {
            if (stats) |s| {
                s.derive_ns +|= elapsed(options, start);
                s.skipped_float += 1;
            }
            return error.InexactConversion;
        }
    }

    // Strict exact violation check at `x_lp`: require `sum g_j * x_lp[j] - rhs > 0` in `cert.Sum`!
    var violation = cert.Sum{};
    for (term_list.items) |t| violation.add(t.coefficient, x_lp[t.variable]);
    violation.add(-rhs_f64, 1);
    if (!violation.valid or violation.negative or violation.zero()) {
        if (stats) |s| {
            s.derive_ns +|= elapsed(options, start);
            s.no_violation += 1;
        }
        return error.NoViolation;
    }

    const terms_owned = term_list.toOwnedSlice(g) catch |err| {
        if (stats) |s| s.derive_ns +|= elapsed(options, start);
        return err;
    };
    errdefer if (slices_owned) g.free(terms_owned);

    if (stats) |s| s.derive_ns +|= elapsed(options, start);

    const verify_start = stamp(options);
    var proof = CoverProof{
        .allocator = g,
        .source = source,
        .source_row = row_idx,
        .sign = sign,
        .binary_vars = kr.binary_vars,
        .complemented = kr.complemented,
        .weights = kr.weights,
        .capacity = kr.capacity,
        .cover_vars = cover_vars,
        .lift_order = lift_order,
        .lifted_coeffs = lifted_coeffs,
        .source_coeffs = source_coeffs,
        .exact_rhs = exact_rhs,
        .terms = terms_owned,
        .rhs = rhs_f64,
    };
    // Transfer ownership of `source`, `kr`, and all owned slices into `proof`.
    source = model.Model.init(g);
    kr_owned = false;
    slices_owned = false;
    errdefer proof.deinit();

    const ok = proof.verify(&proof.source) catch |err| {
        if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
        return err;
    };
    if (stats) |s| s.verify_ns +|= elapsed(options, verify_start);
    if (!ok) return error.InvalidCoverProof;

    if (GuardedClock.upstreamMutated(options.clock) or !proof.matches(m)) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    if (stats) |s| s.compiled += 1;
    return proof;
}

fn isIgnorableSkip(err: anyerror) bool {
    return switch (err) {
        error.InfiniteRowBound,
        error.UnboundedNonBinary,
        error.NoActiveBinaries,
        error.NegativeCapacity,
        error.InfeasibleBounds,
        error.NoCover,
        error.TimeLimit,
        error.NoViolation,
        error.Overflow,
        error.UnrepresentableDyadic,
        error.InexactConversion,
        error.DimensionLimit,
        => true,
        else => false,
    };
}

/// Atomic batch separator over all rows of `m` at fractional LP point `lp.x`:
/// - Snapshots `m` before any `Clock.now` callback;
/// - Stages owned, independently `CoverProof.verify`-checked cut rows (`terms <= rhs`);
/// - Reserves capacity on `m.constraints` before checking `sameModel(&snapshot, m)`
///   after the final `Clock.now` observation;
/// - Commits all staged cuts without allocating or invoking callbacks (on OOM or
///   source drift, appends zero cuts!).
pub fn separate(
    m: *model.Model,
    lp: *const model.LpSolution,
    limit: usize,
    options: Options,
    stats: *Stats,
) !usize {
    if (limit == 0) return 0;
    if (GuardedClock.upstreamMutated(options.clock)) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    if (lp.status != .optimal or lp.x.len != m.variables.items.len) {
        stats.rejected_source += 1;
        return 0;
    }
    var snapshot = m.clone(m.allocator) catch |err| {
        if (err != error.OutOfMemory) stats.rejected_source += 1;
        return err;
    };
    defer snapshot.deinit();

    validateLinearModel(&snapshot) catch {
        stats.rejected_source += 1;
        return 0;
    };
    if (!sameModel(&snapshot, &lp.source)) {
        stats.rejected_source += 1;
        return 0;
    }

    const batch_start = stamp(options);
    var pending: std.ArrayList(model.Row) = .empty;
    defer {
        for (pending.items) |r| m.allocator.free(r.terms);
        pending.deinit(m.allocator);
    }

    const signs = [_]RowSign{ .upper, .lower };
    row_scan: for (0..snapshot.constraints.items.len) |r_idx| {
        for (signs) |sgn| {
            if (pending.items.len >= limit) break :row_scan;
            if (budgetExceeded(options, batch_start)) {
                stats.stopped_budget += 1;
                break :row_scan;
            }
            const r = snapshot.constraints.items[r_idx];
            const bnd = if (sgn == .upper) r.upper else r.lower;
            if (!std.math.isFinite(bnd)) continue;

            var proof = deriveRow(m.allocator, &snapshot, r_idx, sgn, lp.x, options, stats) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (isIgnorableSkip(err)) continue;
                return err;
            };
            defer proof.deinit();

            // Double-check duplicate against already-staged cuts in this batch so we never emit identical rows.
            var duplicate = false;
            for (pending.items) |prev| {
                if (prev.upper == proof.rhs and prev.terms.len == proof.terms.len) {
                    var same_terms = true;
                    for (prev.terms, proof.terms) |pt, qt| {
                        if (pt.variable != qt.variable or pt.coefficient != qt.coefficient) {
                            same_terms = false;
                            break;
                        }
                    }
                    if (same_terms) {
                        duplicate = true;
                        break;
                    }
                }
            }
            if (duplicate) continue;

            try pending.append(m.allocator, .{
                .terms = proof.terms,
                .lower = -model.inf,
                .upper = proof.rhs,
            });
            proof.terms = &.{};
        }
    }

    // Reserve capacity BEFORE the final source-match check so committing cannot
    // invoke allocator or clock callbacks.
    try m.constraints.ensureUnusedCapacity(m.allocator, pending.items.len);
    _ = stamp(options);
    if (GuardedClock.upstreamMutated(options.clock) or !sameModel(&snapshot, m)) {
        stats.rejected_source += 1;
        return 0;
    }
    if (GuardedClock.upstreamExpired(options.clock)) {
        stats.stopped_budget += 1;
        return 0;
    }
    const admitted = pending.items.len;
    m.constraints.appendSliceAssumeCapacity(pending.items);
    pending.clearRetainingCapacity();
    stats.admitted += admitted;
    return admitted;
}
