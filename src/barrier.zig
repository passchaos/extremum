//! Pure-Zig Primal-Dual Predictor-Corrector (Mehrotra / Nesterov-Todd) Interior-Point
//! Barrier Solver for LP, Convex Sparse/Diagonal QP, and Second-Order Cone Programming
//! (SOCP & Rotated SOCP) with Certified Dual Bounds (`extremum.barrier`, v0.2.0).
//!
//! Solves conic-quadratic programs on an authoritative `model.Model` `m` (plus optional
//! higher-dimensional second-order / rotated second-order `ConicConstraint`s in `Options`):
//! - Linear constraints `lower <= a_i^T x <= upper` and variable box bounds `l_j <= x_j <= u_j`,
//! - Normalized minimization objectives `(1/2) x^T Q x + c^T x + offset`, with exact
//!   PSD certification via `curvature.ensurePsd`. As in `Model.solveLp`, costs and
//!   offset are already normalized; `objective_sense` only affects source reporting.
//! - 3D Coulomb cones on `Model.cones` (`sqrt(t1^2 + t2^2) <= mu * normal`),
//! - Arbitrary-dimension standard second-order cones `||u_{1..k-1}||_2 <= u_0` (`u = A_c x + b_c`),
//! - Arbitrary-dimension rotated second-order cones `2 u_0 u_1 >= ||u_{2..k-1}||_2^2`, `u_0, u_1 >= 0`
//!   (numerically mapped to a standard Lorentz cone during NT steps, then independently
//!   verified in the ORIGINAL rotated coordinates; no rounded transform enters the proof).
//!
//! **Rigorous Outward-Rounded & Exact-Rational `BarrierCertificate`**:
//! Never trusts raw floating-point solver residuals blindly. Before returning `.optimal`,
//! `BarrierCertificate.verify` independently proves:
//! 1. Exact PSD curvature of `Q` (`curvature.ensurePsd`),
//! 2. Rigorous primal bound, linear row, `Model.Cone`, and `ConicConstraint` feasibility
//!    using exact `certificate.Sum` / `rational_basis.Rational` (`i128`/`i256`) with outward
//!    IEEE-754 interval fallback (`nextAfter(..., +inf)` / `nextAfter(..., -inf)`),
//! 3. Rigorous dual cone membership (`s_0 >= 0` and `s_0^2 - sum_{i>=1} s_i^2 >= 0` in exact
//!    `Rational` / `certificate.Sum` or outward IEEE-754 interval arithmetic — ZERO tolerance!),
//! 4. Certified finite dual bound (`certified_dual_bound`) via exact/outward Lagrangian
//!    bounding of `(1/2) x^T Q x + r_d^T x` over variable bounds (or exact stationarity when
//!    `r_d == 0`), certifying `certified_duality_gap <= options.tolerance`!
const std = @import("std");
const model = @import("model.zig");
const sparse = @import("sparse.zig");
const curvature = @import("curvature.zig");
const cert = @import("certificate.zig");
const rb = @import("rational_basis.zig");
const Allocator = std.mem.Allocator;

pub const R = rb.Rational;

pub const Clock = struct {
    context: *anyopaque,
    now: *const fn (*anyopaque) i128,
};

pub const ConeKind = enum {
    /// Standard Lorentz / second-order cone: `u_0 >= sqrt(sum_{i=1}^{k-1} u_i^2)` (`k >= 2`).
    second_order,
    /// Rotated second-order cone: `2 u_0 u_1 >= sum_{i=2}^{k-1} u_i^2`, `u_0 >= 0`, `u_1 >= 0` (`k >= 3`).
    rotated_second_order,
};

/// Coordinate-wise affine cone expression `u_coord = sum_t terms[t].coefficient * x[terms[t].variable] + offset`.
pub const AffineExpr = struct {
    terms: []const model.Term = &.{},
    offset: f64 = 0,
};

/// General multi-dimensional SOC or Rotated SOC constraint.
/// Specify EITHER `variables` (for direct variable cones `u_i = scale_i * x[variables[i]] + offsets[i]`)
/// OR `coords` (general affine rows `u_i = a_i^T x + b_i`).
pub const ConicConstraint = struct {
    kind: ConeKind = .second_order,
    variables: []const usize = &.{},
    scales: []const f64 = &.{},
    offsets: []const f64 = &.{},
    coords: []const AffineExpr = &.{},
};

pub const Options = struct {
    tolerance: f64 = 1e-8,
    max_iterations: usize = 100,
    /// Extra arbitrary-dimension SOC / Rotated SOC constraints beyond `Model.cones`.
    conic_constraints: []const ConicConstraint = &.{},
    /// Primal/dual KKT diagonal regularization floor for rank-deficient/free systems.
    regularization: f64 = 1e-11,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Status = enum {
    optimal,
    iteration_limit,
    time_limit,
    numerical_limit,
};

pub const Stats = struct {
    calls: usize = 0,
    iterations: usize = 0,
    kkt_factorizations: usize = 0,
    certified: usize = 0,
    rejected_source: usize = 0,
    solve_ns: u64 = 0,
    verify_ns: u64 = 0,
};

/// Owned canonical cone record stored inside `BarrierCertificate` for standalone re-verification.
pub const OwnedCoord = struct {
    terms: []model.Term,
    offset: f64,
};

pub const OwnedCone = struct {
    kind: ConeKind,
    coords: []OwnedCoord,

    pub fn deinit(c: *OwnedCone, g: Allocator) void {
        for (c.coords) |coord| g.free(coord.terms);
        g.free(c.coords);
        c.* = undefined;
    }
};

/// Dual multiplier slice for a single cone (`Model.cones` first, followed by `Options.conic_constraints`).
pub const ConeDual = struct {
    kind: ConeKind,
    s: []f64,
};

/// Outward-rounded IEEE-754 interval `[lo, hi]` guaranteed to enclose the true real value.
pub const Interval = struct {
    lo: f64,
    hi: f64,

    pub fn point(v: f64) Interval {
        return .{ .lo = v, .hi = v };
    }

    pub fn add(a: Interval, b: Interval) Interval {
        @setFloatMode(.strict);
        if (a.lo == a.hi and b.lo == b.hi) {
            var sum = cert.Sum{};
            sum.add(a.lo, 1);
            sum.add(b.lo, 1);
            if (sumToInterval(sum)) |iv| return iv;
        }
        const raw_lo = a.lo + b.lo;
        const raw_hi = a.hi + b.hi;
        return .{
            .lo = if (std.math.isNan(raw_lo)) -model.inf else if (raw_lo == -model.inf) -model.inf else std.math.nextAfter(f64, raw_lo, -model.inf),
            .hi = if (std.math.isNan(raw_hi)) model.inf else if (raw_hi == model.inf) model.inf else std.math.nextAfter(f64, raw_hi, model.inf),
        };
    }

    pub fn sub(a: Interval, b: Interval) Interval {
        return add(a, .{ .lo = -b.hi, .hi = -b.lo });
    }

    pub fn scalePos(a: Interval, c: f64) Interval {
        @setFloatMode(.strict);
        if (c == 0) return .{ .lo = 0, .hi = 0 };
        if (a.lo == a.hi) return mulScalar(a.lo, c);
        if (c > 0) {
            const rl = a.lo * c;
            const rh = a.hi * c;
            return .{
                .lo = if (std.math.isNan(rl)) -model.inf else if (rl == -model.inf) -model.inf else std.math.nextAfter(f64, rl, -model.inf),
                .hi = if (std.math.isNan(rh)) model.inf else if (rh == model.inf) model.inf else std.math.nextAfter(f64, rh, model.inf),
            };
        } else {
            const rl = a.hi * c;
            const rh = a.lo * c;
            return .{
                .lo = if (std.math.isNan(rl)) -model.inf else if (rl == -model.inf) -model.inf else std.math.nextAfter(f64, rl, -model.inf),
                .hi = if (std.math.isNan(rh)) model.inf else if (rh == model.inf) model.inf else std.math.nextAfter(f64, rh, model.inf),
            };
        }
    }

    pub fn mulScalar(a: f64, b: f64) Interval {
        @setFloatMode(.strict);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return .{ .lo = -model.inf, .hi = model.inf };
        if (a == 0 or b == 0) return .{ .lo = 0, .hi = 0 };
        var s = cert.Sum{};
        s.add(a, b);
        if (s.valid) {
            if (s.exactValue()) |ev| return .{ .lo = ev, .hi = ev };
            if (s.value()) |rv| {
                return .{
                    .lo = std.math.nextAfter(f64, rv, -model.inf),
                    .hi = std.math.nextAfter(f64, rv, model.inf),
                };
            }
        }
        const p = a * b;
        if (!std.math.isFinite(p)) return .{ .lo = -model.inf, .hi = model.inf };
        return .{
            .lo = std.math.nextAfter(f64, p, -model.inf),
            .hi = std.math.nextAfter(f64, p, model.inf),
        };
    }
};

fn sumToInterval(s: cert.Sum) ?Interval {
    if (!s.valid) return null;
    if (s.zero()) return .{ .lo = 0, .hi = 0 };
    if (s.exactValue()) |ev| return .{ .lo = ev, .hi = ev };
    const rv = s.value() orelse return null;
    return .{
        .lo = std.math.nextAfter(f64, rv, -model.inf),
        .hi = std.math.nextAfter(f64, rv, model.inf),
    };
}

/// Self-contained primal-dual KKT & dual-bound certificate for LP, Convex QP, SOCP, and Rotated SOCP.
pub const BarrierCertificate = struct {
    allocator: Allocator,
    source: model.Model,
    extra_cones: []OwnedCone,
    x: []f64,
    y_row_lower: []f64,
    y_row_upper: []f64,
    z_lower: []f64,
    z_upper: []f64,
    cone_duals: []ConeDual,
    /// Normalized minimization objective (1/2) x^T Q x + c^T x + objective_offset.
    primal_objective: f64,
    /// Rigorous lower bound on the normalized minimum; primal feasibility is tolerance-qualified.
    certified_dual_bound: f64,
    /// Objective value in source.objective_sense (+primal_objective for .minimize, -primal_objective for .maximize).
    source_objective: f64,
    /// Certified dual bound in source.objective_sense (lower bound for .minimize, upper bound for .maximize).
    source_dual_bound: f64,
    certified_duality_gap: f64,
    max_primal_violation: f64,
    max_dual_residual: f64,
    /// True iff every cone dual also passes checked Rational membership (vacuous for LP).
    /// Other certificate claims always use exact sums / outward intervals.
    exact_rational_certified: bool,

    pub fn deinit(c: *BarrierCertificate) void {
        const g = c.allocator;
        c.source.deinit();
        for (c.extra_cones) |*ec| ec.deinit(g);
        g.free(c.extra_cones);
        g.free(c.x);
        g.free(c.y_row_lower);
        g.free(c.y_row_upper);
        g.free(c.z_lower);
        g.free(c.z_upper);
        for (c.cone_duals) |cd| g.free(cd.s);
        g.free(c.cone_duals);
        c.* = undefined;
    }

    pub fn matches(c: *const BarrierCertificate, m: *const model.Model, extra: []const ConicConstraint) bool {
        if (!sameModelFull(&c.source, m)) return false;
        if (c.extra_cones.len != extra.len) return false;
        const n = m.variables.items.len;
        for (c.extra_cones, extra) |owned, ext| {
            if (!sameConeSpec(owned, ext, n)) return false;
        }
        return true;
    }

    pub fn verify(c: *const BarrierCertificate, m: *const model.Model, extra: []const ConicConstraint, tol: f64) !bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(tol) or tol < 0) return false;
        if (!c.matches(m, extra)) return false;
        if (!validCertificateSource(&c.source, c.extra_cones)) return false;

        const g = c.allocator;
        const n = c.source.variables.items.len;
        const m_rows = c.source.constraints.items.len;
        const n_model_cones = c.source.cones.items.len;
        const total_cones = n_model_cones + c.extra_cones.len;

        if (c.x.len != n or c.y_row_lower.len != m_rows or c.y_row_upper.len != m_rows or
            c.z_lower.len != n or c.z_upper.len != n or c.cone_duals.len != total_cones)
        {
            return false;
        }
        if (!allFinite(c.x) or !allFinite(c.y_row_lower) or !allFinite(c.y_row_upper) or
            !allFinite(c.z_lower) or !allFinite(c.z_upper) or
            !std.math.isFinite(c.primal_objective) or !std.math.isFinite(c.certified_dual_bound) or
            !std.math.isFinite(c.certified_duality_gap) or !std.math.isFinite(c.max_primal_violation) or
            !std.math.isFinite(c.max_dual_residual))
        {
            return false;
        }

        const p_dense = try g.alloc(f64, n * n);
        defer g.free(p_dense);
        @memset(p_dense, 0);
        for (c.source.quadratic.items) |e| {
            if (e.row >= n or e.col >= n or !std.math.isFinite(e.value)) return false;
            p_dense[e.row * n + e.col] = e.value;
        }
        curvature.ensurePsd(g, n, p_dense) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };

        for (c.y_row_lower) |v| if (v < 0) return false;
        for (c.y_row_upper) |v| if (v < 0) return false;
        for (c.z_lower) |v| if (v < 0) return false;
        for (c.z_upper) |v| if (v < 0) return false;

        for (0..total_cones) |ci| {
            const cd = c.cone_duals[ci];
            if (!allFinite(cd.s)) return false;
            const expected_kind: ConeKind = if (ci < n_model_cones) .second_order else c.extra_cones[ci - n_model_cones].kind;
            const expected_dim: usize = if (ci < n_model_cones) 3 else c.extra_cones[ci - n_model_cones].coords.len;
            if (cd.kind != expected_kind or cd.s.len != expected_dim) return false;
            if (!verifyDualConeExactOrOutward(cd.kind, cd.s)) return false;
        }

        var max_p_viol: f64 = 0;
        for (c.source.variables.items, c.x) |v, xv| {
            if (v.lower > v.upper) return false;
            if (std.math.isFinite(v.lower)) {
                const viol = Interval.sub(Interval.point(v.lower), Interval.point(xv)).hi;
                if (viol > max_p_viol) max_p_viol = viol;
            }
            if (std.math.isFinite(v.upper)) {
                const viol = Interval.sub(Interval.point(xv), Interval.point(v.upper)).hi;
                if (viol > max_p_viol) max_p_viol = viol;
            }
        }
        for (c.source.constraints.items) |r| {
            if (r.lower > r.upper) return false;
            var act = cert.Sum{};
            for (r.terms) |t| act.add(t.coefficient, c.x[t.variable]);
            const iv = sumToInterval(act) orelse return false;
            if (std.math.isFinite(r.lower)) {
                const viol = Interval.sub(Interval.point(r.lower), iv).hi;
                if (viol > max_p_viol) max_p_viol = viol;
            }
            if (std.math.isFinite(r.upper)) {
                const viol = Interval.sub(iv, Interval.point(r.upper)).hi;
                if (viol > max_p_viol) max_p_viol = viol;
            }
        }
        for (c.source.cones.items) |mc| {
            var normal_sum = cert.Sum{};
            normal_sum.add(mc.mu, c.x[mc.normal]);
            const normal_iv = sumToInterval(normal_sum) orelse return false;
            const viol = conePrimalViolationOutward(.second_order, &.{ normal_iv, Interval.point(c.x[mc.tangent1]), Interval.point(c.x[mc.tangent2]) });
            if (viol > max_p_viol) max_p_viol = viol;
        }
        for (c.extra_cones) |ec| {
            const u_ivs = try g.alloc(Interval, ec.coords.len);
            defer g.free(u_ivs);
            for (ec.coords, 0..) |coord, k| {
                var s = cert.Sum{};
                s.add(coord.offset, 1);
                for (coord.terms) |t| s.add(t.coefficient, c.x[t.variable]);
                u_ivs[k] = sumToInterval(s) orelse return false;
            }
            const viol = conePrimalViolationOutward(ec.kind, u_ivs);
            if (viol > max_p_viol) max_p_viol = viol;
        }
        if (max_p_viol > tol or c.max_primal_violation < max_p_viol or c.max_primal_violation > tol) return false;

        if (!std.math.isFinite(c.source_objective) or !std.math.isFinite(c.source_dual_bound)) return false;
        const metrics = try computeCertifiedBounds(g, &c.source, p_dense, c.extra_cones, c.x, c.y_row_lower, c.y_row_upper, c.z_lower, c.z_upper, c.cone_duals);
        if (!metrics.valid) return false;

        if (c.certified_dual_bound > metrics.dual_min_lo) return false;
        if (c.primal_objective < metrics.primal_min_iv.lo or c.primal_objective > metrics.primal_min_iv.hi) return false;
        const true_gap_upper = Interval.sub(metrics.primal_min_iv, .{ .lo = c.certified_dual_bound, .hi = c.certified_dual_bound }).hi;
        if (c.certified_duality_gap < @max(0.0, true_gap_upper) or c.certified_duality_gap > tol) return false;
        if (c.max_dual_residual < metrics.max_dual_res_hi) return false;
        if (c.exact_rational_certified and !metrics.exact_rational_ok) return false;

        if (c.source.objective_sense == .minimize) {
            if (@as(u64, @bitCast(c.source_objective)) != @as(u64, @bitCast(c.primal_objective))) return false;
            if (@as(u64, @bitCast(c.source_dual_bound)) != @as(u64, @bitCast(c.certified_dual_bound))) return false;
        } else {
            if (@as(u64, @bitCast(c.source_objective)) != @as(u64, @bitCast(-c.primal_objective))) return false;
            if (@as(u64, @bitCast(c.source_dual_bound)) != @as(u64, @bitCast(-c.certified_dual_bound))) return false;
        }
        return true;
    }
};

pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    x: []f64,
    y: []f64,
    objective: f64,
    dual_bound: f64,
    source_objective: f64,
    source_dual_bound: f64,
    duality_gap: f64,
    iterations: usize,
    primal_residual: f64,
    dual_residual: f64,
    certificate: ?BarrierCertificate = null,

    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.allocator.free(s.y);
        if (s.certificate) |*cert_ptr| cert_ptr.deinit();
        s.* = undefined;
    }

    pub fn verify(s: *const Solution, m: *const model.Model, extra: []const ConicConstraint, tol: f64) !bool {
        @setFloatMode(.strict);
        if (s.status != .optimal) return false;
        const cp = if (s.certificate) |*p| p else return false;
        if (s.x.len != cp.x.len or s.y.len != cp.y_row_lower.len or s.y.len != cp.y_row_upper.len) return false;
        for (s.x, cp.x) |a, b| if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(b))) return false;
        for (s.y, cp.y_row_lower, cp.y_row_upper) |a, lo, hi| {
            if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(lo - hi))) return false;
        }
        if (s.objective != cp.primal_objective or s.dual_bound != cp.certified_dual_bound or
            s.source_objective != cp.source_objective or s.source_dual_bound != cp.source_dual_bound or
            s.duality_gap != cp.certified_duality_gap or s.primal_residual != cp.max_primal_violation or
            s.dual_residual != cp.max_dual_residual) return false;
        return cp.verify(m, extra, tol);
    }
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    const sub = @subWithOverflow(stamp(o), start);
    if (sub[1] != 0) return 0;
    const d = sub[0];
    return if (d > 0) @intCast(@min(d, std.math.maxInt(u64))) else 0;
}

fn budgetExceeded(o: Options, start: i128) bool {
    if (o.max_time_ns) |budget_ns| {
        if (o.clock != null and elapsed(o, start) >= budget_ns) return true;
    }
    return false;
}

fn allFinite(xs: []const f64) bool {
    for (xs) |v| if (!std.math.isFinite(v)) return false;
    return true;
}

// Validate mutable public proof/source metadata before indexing any source coordinate.
fn validCertificateSource(m: *const model.Model, extra: []const OwnedCone) bool {
    const n = m.variables.items.len;
    if (!std.math.isFinite(m.objective_offset) or (n != 0 and n > std.math.maxInt(usize) / n)) return false;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost) or std.math.isNan(v.lower) or std.math.isNan(v.upper) or
            v.lower == model.inf or v.upper == -model.inf or v.lower > v.upper) return false;
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or r.lower == model.inf or r.upper == -model.inf or r.lower > r.upper) return false;
        for (r.terms) |t| if (t.variable >= n or !std.math.isFinite(t.coefficient)) return false;
    }
    for (m.quadratic.items, 0..) |q, k| {
        if (q.row >= n or q.col >= n or !std.math.isFinite(q.value)) return false;
        if (k > 0) {
            const prev = m.quadratic.items[k - 1];
            if (q.row < prev.row or (q.row == prev.row and q.col <= prev.col)) return false;
        }
    }
    for (m.cones.items) |c| {
        if (c.normal >= n or c.tangent1 >= n or c.tangent2 >= n or
            c.normal == c.tangent1 or c.normal == c.tangent2 or c.tangent1 == c.tangent2 or
            !std.math.isFinite(c.mu) or c.mu <= 0) return false;
    }
    for (extra) |c| {
        const min_dim: usize = if (c.kind == .second_order) 2 else 3;
        if (c.coords.len < min_dim) return false;
        for (c.coords) |co| {
            if (!std.math.isFinite(co.offset)) return false;
            for (co.terms, 0..) |t, k| {
                if (t.variable >= n or !std.math.isFinite(t.coefficient)) return false;
                if (k > 0 and co.terms[k - 1].variable >= t.variable) return false;
            }
        }
    }
    return true;
}

fn sameModelFull(a: *const model.Model, b: *const model.Model) bool {
    if (a.variables.items.len != b.variables.items.len or
        a.constraints.items.len != b.constraints.items.len or
        a.quadratic.items.len != b.quadratic.items.len or
        a.cones.items.len != b.cones.items.len or
        @as(u64, @bitCast(a.objective_offset)) != @as(u64, @bitCast(b.objective_offset)) or
        a.objective_sense != b.objective_sense)
    {
        return false;
    }
    for (a.variables.items, b.variables.items) |u, v| {
        if (@as(u64, @bitCast(u.lower)) != @as(u64, @bitCast(v.lower)) or
            @as(u64, @bitCast(u.upper)) != @as(u64, @bitCast(v.upper)) or
            @as(u64, @bitCast(u.cost)) != @as(u64, @bitCast(v.cost)) or
            u.kind != v.kind) return false;
    }
    for (a.constraints.items, b.constraints.items) |u, v| {
        if (@as(u64, @bitCast(u.lower)) != @as(u64, @bitCast(v.lower)) or
            @as(u64, @bitCast(u.upper)) != @as(u64, @bitCast(v.upper)) or
            u.terms.len != v.terms.len) return false;
        for (u.terms, v.terms) |tu, tv| {
            if (tu.variable != tv.variable or @as(u64, @bitCast(tu.coefficient)) != @as(u64, @bitCast(tv.coefficient))) return false;
        }
    }
    for (a.quadratic.items, b.quadratic.items) |u, v| {
        if (u.row != v.row or u.col != v.col or @as(u64, @bitCast(u.value)) != @as(u64, @bitCast(v.value))) return false;
    }
    for (a.cones.items, b.cones.items) |u, v| {
        if (u.normal != v.normal or u.tangent1 != v.tangent1 or u.tangent2 != v.tangent2 or
            @as(u64, @bitCast(u.mu)) != @as(u64, @bitCast(v.mu))) return false;
    }
    return true;
}

fn cloneExtraCones(g: Allocator, extra: []const ConicConstraint, n: usize) ![]OwnedCone {
    const out = try g.alloc(OwnedCone, extra.len);
    var out_owned = true;
    var init_cones: usize = 0;
    errdefer if (out_owned) {
        for (out[0..init_cones]) |*oc| oc.deinit(g);
        g.free(out);
    };

    for (extra, 0..) |cc, idx| {
        const use_vars = cc.variables.len != 0;
        if (use_vars and cc.coords.len != 0) return error.InvalidCone;
        if (!use_vars and (cc.scales.len != 0 or cc.offsets.len != 0)) return error.InvalidCone;
        const dim = if (use_vars) cc.variables.len else cc.coords.len;
        const min_dim: usize = switch (cc.kind) {
            .second_order => 2,
            .rotated_second_order => 3,
        };
        if (dim < min_dim) return error.InvalidCone;

        if (use_vars) {
            if (cc.scales.len != 0 and cc.scales.len != dim) return error.InvalidCone;
            if (cc.offsets.len != 0 and cc.offsets.len != dim) return error.InvalidCone;
        }

        const coords = try g.alloc(OwnedCoord, dim);
        var coords_owned = true;
        var init_coords: usize = 0;
        errdefer if (coords_owned) {
            for (coords[0..init_coords]) |c| g.free(c.terms);
            g.free(coords);
        };

        if (use_vars) {
            for (0..dim) |k| {
                const v = cc.variables[k];
                if (v >= n) return error.InvalidCone;
                const sc: f64 = if (cc.scales.len != 0) cc.scales[k] else 1.0;
                const off: f64 = if (cc.offsets.len != 0) cc.offsets[k] else 0.0;
                if (!std.math.isFinite(sc) or !std.math.isFinite(off)) return error.InvalidCone;
                const terms: []model.Term = if (sc != 0) blk: {
                    const t = try g.alloc(model.Term, 1);
                    t[0] = .{ .variable = v, .coefficient = sc };
                    break :blk t;
                } else try g.alloc(model.Term, 0);
                coords[k] = .{ .terms = terms, .offset = off };
                init_coords += 1;
            }
        } else {
            for (cc.coords, 0..) |ae, k| {
                if (!std.math.isFinite(ae.offset)) return error.InvalidCone;
                for (ae.terms) |t| {
                    if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidCone;
                }
                const coalesced = try coalesceTerms(g, ae.terms, n);
                coords[k] = .{ .terms = coalesced, .offset = ae.offset };
                init_coords += 1;
            }
        }

        out[idx] = .{ .kind = cc.kind, .coords = coords };
        coords_owned = false;
        init_cones += 1;
    }
    out_owned = false;
    return out;
}

fn coalesceTerms(g: Allocator, terms: []const model.Term, n: usize) ![]model.Term {
    var copy = try g.dupe(model.Term, terms);
    var copy_owned = true;
    errdefer if (copy_owned) g.free(copy);
    for (copy) |t| if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidCone;
    std.mem.sort(model.Term, copy, {}, struct {
        fn less(_: void, a: model.Term, b: model.Term) bool {
            return a.variable < b.variable;
        }
    }.less);
    var first: usize = 0;
    var count: usize = 0;
    while (first < copy.len) {
        const v = copy[first].variable;
        var s = cert.Sum{};
        var end = first;
        while (end < copy.len and copy[end].variable == v) : (end += 1) s.add(copy[end].coefficient, 1);
        const coeff = s.exactValue() orelse return error.UnrepresentableCoefficient;
        if (coeff != 0) {
            copy[count] = .{ .variable = v, .coefficient = coeff };
            count += 1;
        }
        first = end;
    }
    copy = try g.realloc(copy, count);
    copy_owned = false;
    return copy;
}

fn sameConeSpec(owned: OwnedCone, ext: ConicConstraint, n: usize) bool {
    if (owned.kind != ext.kind) return false;
    const use_vars = ext.variables.len != 0;
    if (use_vars and ext.coords.len != 0) return false;
    if (!use_vars and (ext.scales.len != 0 or ext.offsets.len != 0)) return false;
    const dim = if (use_vars) ext.variables.len else ext.coords.len;
    if (owned.coords.len != dim or dim < (if (owned.kind == .second_order) @as(usize, 2) else 3)) return false;
    if (use_vars) {
        if (ext.scales.len != 0 and ext.scales.len != dim) return false;
        if (ext.offsets.len != 0 and ext.offsets.len != dim) return false;
        for (0..dim) |k| {
            const v = ext.variables[k];
            if (v >= n) return false;
            const sc: f64 = if (ext.scales.len != 0) ext.scales[k] else 1.0;
            const off: f64 = if (ext.offsets.len != 0) ext.offsets[k] else 0.0;
            if (@as(u64, @bitCast(owned.coords[k].offset)) != @as(u64, @bitCast(off))) return false;
            if (sc == 0) {
                if (owned.coords[k].terms.len != 0) return false;
            } else {
                if (owned.coords[k].terms.len != 1) return false;
                if (owned.coords[k].terms[0].variable != v or
                    @as(u64, @bitCast(owned.coords[k].terms[0].coefficient)) != @as(u64, @bitCast(sc))) return false;
            }
        }
        return true;
    } else {
        for (owned.coords, ext.coords) |oc, ec| {
            if (@as(u64, @bitCast(oc.offset)) != @as(u64, @bitCast(ec.offset))) return false;
            if (oc.terms.len == ec.terms.len) {
                var direct_match = true;
                for (oc.terms, ec.terms) |tu, tv| {
                    if (tu.variable != tv.variable or @as(u64, @bitCast(tu.coefficient)) != @as(u64, @bitCast(tv.coefficient))) {
                        direct_match = false;
                        break;
                    }
                }
                if (direct_match) continue;
            }
            for (ec.terms) |t| if (t.variable >= n or !std.math.isFinite(t.coefficient)) return false;
            for (oc.terms) |tu| {
                var s = cert.Sum{};
                for (ec.terms) |tv| if (tv.variable == tu.variable) s.add(tv.coefficient, 1);
                const ev = s.exactValue() orelse return false;
                if (@as(u64, @bitCast(ev)) != @as(u64, @bitCast(tu.coefficient))) return false;
            }
            for (ec.terms) |tv| {
                var found = false;
                for (oc.terms) |tu| if (tu.variable == tv.variable) {
                    found = true;
                    break;
                };
                if (!found) {
                    var s = cert.Sum{};
                    for (ec.terms) |tw| if (tw.variable == tv.variable) s.add(tw.coefficient, 1);
                    const ev = s.exactValue() orelse return false;
                    if (ev != 0) return false;
                }
            }
        }
        return true;
    }
}

const ClockGuard = struct {
    original: *const model.Model,
    snapshot: *const model.Model,
    extra_live: []const ConicConstraint,
    extra_snap: []const OwnedCone,
    n: usize,
    clock: ?Clock,
    mutated: bool = false,

    fn sourcesMatch(guard: *const ClockGuard) bool {
        if (!sameModelFull(guard.snapshot, guard.original)) return false;
        if (guard.extra_snap.len != guard.extra_live.len) return false;
        for (guard.extra_snap, guard.extra_live) |oc, ec| {
            if (!sameConeSpec(oc, ec, guard.n)) return false;
        }
        return true;
    }

    fn check(guard: *ClockGuard) bool {
        if (!guard.sourcesMatch()) guard.mutated = true;
        return !guard.mutated;
    }

    fn now(context: *anyopaque) i128 {
        const guard: *@This() = @ptrCast(@alignCast(context));
        if (!guard.sourcesMatch()) guard.mutated = true;
        const t = if (guard.clock) |c| c.now(c.context) else 0;
        if (!guard.sourcesMatch()) guard.mutated = true;
        return t;
    }
};

/// Zero-tolerance verification of dual cone membership (`s` in `K*`):
/// - `.second_order`: `s[0] >= 0` and `s[0]^2 - sum_{i=1}^{k-1} s[i]^2 >= 0`
/// - `.rotated_second_order`: `s[0] >= 0, s[1] >= 0` and `2 s[0] s[1] - sum_{i=2}^{k-1} s[i]^2 >= 0`
pub fn verifyDualConeExactOrOutward(kind: ConeKind, s: []const f64) bool {
    @setFloatMode(.strict);
    if (!allFinite(s)) return false;
    switch (kind) {
        .second_order => {
            if (s.len < 2 or s[0] < 0) return false;
            var quad = cert.Sum{};
            quad.add(s[0], s[0]);
            for (s[1..]) |si| quad.add(-si, si);
            if (quad.valid) return quad.nonNegative();
            var acc = Interval.mulScalar(s[0], s[0]);
            for (s[1..]) |si| acc = Interval.sub(acc, Interval.mulScalar(si, si));
            return acc.lo >= 0;
        },
        .rotated_second_order => {
            if (s.len < 3 or s[0] < 0 or s[1] < 0) return false;
            var quad = cert.Sum{};
            quad.add(s[0], s[1]);
            quad.add(s[0], s[1]);
            for (s[2..]) |si| quad.add(-si, si);
            if (quad.valid) return quad.nonNegative();
            var acc = Interval.add(Interval.mulScalar(s[0], s[1]), Interval.mulScalar(s[0], s[1]));
            for (s[2..]) |si| acc = Interval.sub(acc, Interval.mulScalar(si, si));
            return acc.lo >= 0;
        },
    }
}

fn checkDualConeRational(kind: ConeKind, s: []const f64) bool {
    switch (kind) {
        .second_order => {
            if (s.len < 2 or s[0] < 0) return false;
            const r0 = R.fromF64(s[0]) catch return false;
            var acc = r0.mul(r0) catch return false;
            for (s[1..]) |si| {
                const ri = R.fromF64(si) catch return false;
                const sq = ri.mul(ri) catch return false;
                acc = acc.sub(sq) catch return false;
            }
            return acc.num >= 0;
        },
        .rotated_second_order => {
            if (s.len < 3 or s[0] < 0 or s[1] < 0) return false;
            const r0 = R.fromF64(s[0]) catch return false;
            const r1 = R.fromF64(s[1]) catch return false;
            const prod = r0.mul(r1) catch return false;
            var acc = prod.add(prod) catch return false;
            for (s[2..]) |si| {
                const ri = R.fromF64(si) catch return false;
                const sq = ri.mul(ri) catch return false;
                acc = acc.sub(sq) catch return false;
            }
            return acc.num >= 0;
        },
    }
}

fn conePrimalViolationOutward(kind: ConeKind, u: []const Interval) f64 {
    @setFloatMode(.strict);
    switch (kind) {
        .second_order => {
            var sq_hi: f64 = 0;
            for (u[1..]) |ui| {
                const m = @max(@abs(ui.lo), @abs(ui.hi));
                const term_hi = Interval.mulScalar(m, m).hi;
                sq_hi = Interval.add(.{ .lo = sq_hi, .hi = sq_hi }, .{ .lo = term_hi, .hi = term_hi }).hi;
            }
            if (!std.math.isFinite(sq_hi)) return model.inf;
            const norm_hi = if (sq_hi == 0) 0.0 else std.math.nextAfter(f64, @sqrt(sq_hi), model.inf);
            const diff = Interval.sub(.{ .lo = norm_hi, .hi = norm_hi }, u[0]).hi;
            return @max(0.0, diff);
        },
        .rotated_second_order => {
            var v: f64 = 0;
            if (-u[0].lo > v) v = -u[0].lo;
            if (-u[1].lo > v) v = -u[1].lo;
            var sq_hi: f64 = 0;
            for (u[2..]) |ui| {
                const m = @max(@abs(ui.lo), @abs(ui.hi));
                const t_hi = Interval.mulScalar(m, m).hi;
                sq_hi = Interval.add(.{ .lo = sq_hi, .hi = sq_hi }, .{ .lo = t_hi, .hi = t_hi }).hi;
            }
            const a0 = @max(0.0, u[0].lo);
            const a1 = @max(0.0, u[1].lo);
            const p01_lo = Interval.mulScalar(a0, a1).lo;
            const two_p01_lo = Interval.mulScalar(2.0, p01_lo).lo;
            const quad_viol = Interval.sub(.{ .lo = sq_hi, .hi = sq_hi }, .{ .lo = two_p01_lo, .hi = two_p01_lo }).hi;
            if (quad_viol > 0) {
                const denom = @max(1.0, a0 + a1);
                const scaled = std.math.nextAfter(f64, quad_viol / denom, model.inf);
                const worst = @max(quad_viol, scaled);
                if (worst > v) v = worst;
            }
            return v;
        },
    }
}

fn projectDualConeExact(kind: ConeKind, s: []f64) void {
    @setFloatMode(.strict);
    switch (kind) {
        .second_order => {
            if (s.len < 2) return;
            var sq_hi: f64 = 0;
            for (s[1..]) |si| {
                const t = Interval.mulScalar(si, si).hi;
                sq_hi = Interval.add(.{ .lo = sq_hi, .hi = sq_hi }, .{ .lo = t, .hi = t }).hi;
            }
            if (!std.math.isFinite(sq_hi)) {
                @memset(s, 0);
                return;
            }
            var min_s0: f64 = if (sq_hi == 0) 0.0 else std.math.nextAfter(f64, @sqrt(sq_hi), model.inf);
            if (s[0] < min_s0) s[0] = min_s0;
            var guard: usize = 0;
            while (!verifyDualConeExactOrOutward(.second_order, s) and guard < 16) : (guard += 1) {
                s[0] = std.math.nextAfter(f64, @max(s[0], min_s0), model.inf);
                min_s0 = s[0];
            }
            if (!verifyDualConeExactOrOutward(.second_order, s)) @memset(s, 0);
        },
        .rotated_second_order => {
            if (s.len < 3) return;
            if (s[0] < 0) s[0] = 0;
            if (s[1] < 0) s[1] = 0;
            var sq_hi: f64 = 0;
            for (s[2..]) |si| {
                const t = Interval.mulScalar(si, si).hi;
                sq_hi = Interval.add(.{ .lo = sq_hi, .hi = sq_hi }, .{ .lo = t, .hi = t }).hi;
            }
            if (!std.math.isFinite(sq_hi)) {
                @memset(s, 0);
                return;
            }
            if (sq_hi > 0) {
                const half_sq = Interval.mulScalar(0.5, sq_hi).hi;
                if (s[0] <= 1e-150 and s[1] <= 1e-150) {
                    const r = std.math.nextAfter(f64, @sqrt(half_sq), model.inf);
                    s[0] = r;
                    s[1] = r;
                } else if (s[0] >= s[1]) {
                    const req1 = std.math.nextAfter(f64, half_sq / s[0], model.inf);
                    if (s[1] < req1) s[1] = req1;
                } else {
                    const req0 = std.math.nextAfter(f64, half_sq / s[1], model.inf);
                    if (s[0] < req0) s[0] = req0;
                }
            }
            var guard: usize = 0;
            while (!verifyDualConeExactOrOutward(.rotated_second_order, s) and guard < 16) : (guard += 1) {
                s[0] = std.math.nextAfter(f64, s[0], model.inf);
                s[1] = std.math.nextAfter(f64, s[1], model.inf);
            }
            if (!verifyDualConeExactOrOutward(.rotated_second_order, s)) @memset(s, 0);
        },
    }
}

const CertifiedMetrics = struct {
    valid: bool = false,
    primal_min_iv: Interval = .{ .lo = 0, .hi = 0 },
    dual_min_lo: f64 = -model.inf,
    max_dual_res_hi: f64 = model.inf,
    exact_rational_ok: bool = false,
};

fn computeCertifiedBounds(
    g: Allocator,
    m: *const model.Model,
    p_dense: []const f64,
    extra_cones: []const OwnedCone,
    x: []const f64,
    y_row_lower: []const f64,
    y_row_upper: []const f64,
    z_lower: []const f64,
    z_upper: []const f64,
    cone_duals: []const ConeDual,
) !CertifiedMetrics {
    @setFloatMode(.strict);
    const n = m.variables.items.len;
    const sign: f64 = 1.0;

    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        if (yl != 0 and !std.math.isFinite(r.lower)) return .{};
        if (yu != 0 and !std.math.isFinite(r.upper)) return .{};
    }
    for (m.variables.items, z_lower, z_upper) |v, zl, zu| {
        if (zl != 0 and !std.math.isFinite(v.lower)) return .{};
        if (zu != 0 and !std.math.isFinite(v.upper)) return .{};
    }

    const qx_iv = try g.alloc(Interval, n);
    defer g.free(qx_iv);
    var xqx_iv = Interval.point(0);
    for (0..n) |i| {
        var row_sum = cert.Sum{};
        for (0..n) |j| {
            const pij = p_dense[i * n + j];
            if (pij != 0) row_sum.add(pij, x[j]);
        }
        qx_iv[i] = sumToInterval(row_sum) orelse return .{};
        if (x[i] != 0) {
            xqx_iv = Interval.add(xqx_iv, Interval.scalePos(qx_iv[i], x[i]));
        }
    }
    const half_xqx_iv = Interval.scalePos(xqx_iv, 0.5);

    var lin_p = cert.Sum{};
    lin_p.add(sign, m.objective_offset);
    for (m.variables.items, x) |v, xv| lin_p.add(sign * v.cost, xv);
    const lin_p_iv = sumToInterval(lin_p) orelse return .{};
    const primal_min_iv = Interval.add(lin_p_iv, half_xqx_iv);

    var lin_rd_sums = try g.alloc(cert.Sum, n);
    defer g.free(lin_rd_sums);
    for (0..n) |j| {
        var s = cert.Sum{};
        s.add(sign, m.variables.items[j].cost);
        s.add(-1.0, z_lower[j]);
        s.add(1.0, z_upper[j]);
        lin_rd_sums[j] = s;
    }
    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        for (r.terms) |t| {
            if (yl != 0) lin_rd_sums[t.variable].add(-t.coefficient, yl);
            if (yu != 0) lin_rd_sums[t.variable].add(t.coefficient, yu);
        }
    }
    const n_mc = m.cones.items.len;
    for (m.cones.items, 0..) |mc, ci| {
        const s = cone_duals[ci].s;
        lin_rd_sums[mc.normal].add(-mc.mu, s[0]);
        lin_rd_sums[mc.tangent1].add(-1.0, s[1]);
        lin_rd_sums[mc.tangent2].add(-1.0, s[2]);
    }
    for (extra_cones, 0..) |ec, idx| {
        const s = cone_duals[n_mc + idx].s;
        for (ec.coords, 0..) |coord, k| {
            if (s[k] == 0) continue;
            for (coord.terms) |t| {
                lin_rd_sums[t.variable].add(-t.coefficient, s[k]);
            }
        }
    }

    var dual_const_sum = cert.Sum{};
    dual_const_sum.add(sign, m.objective_offset);
    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        if (yl != 0) dual_const_sum.add(yl, r.lower);
        if (yu != 0) dual_const_sum.add(-yu, r.upper);
    }
    for (m.variables.items, z_lower, z_upper) |v, zl, zu| {
        if (zl != 0) dual_const_sum.add(zl, v.lower);
        if (zu != 0) dual_const_sum.add(-zu, v.upper);
    }
    for (extra_cones, 0..) |ec, idx| {
        const s = cone_duals[n_mc + idx].s;
        for (ec.coords, 0..) |coord, k| {
            if (coord.offset != 0 and s[k] != 0) {
                dual_const_sum.add(-coord.offset, s[k]);
            }
        }
    }

    const dual_const_iv = sumToInterval(dual_const_sum) orelse return .{};

    // Check whether any variable with infinite lower/upper bound has a nonzero dual residual:
    var need_free_qp = false;
    var max_dual_res_hi: f64 = 0;
    for (0..n) |j| {
        const lin_iv = sumToInterval(lin_rd_sums[j]) orelse return .{};
        const rd_iv = Interval.add(qx_iv[j], lin_iv);
        const abs_hi = @max(@abs(rd_iv.lo), @abs(rd_iv.hi));
        if (abs_hi > max_dual_res_hi) max_dual_res_hi = abs_hi;
        const vj = m.variables.items[j];
        if ((rd_iv.lo > 0 or rd_iv.hi > 0) and !std.math.isFinite(vj.lower)) need_free_qp = true;
        if ((rd_iv.lo < 0 or rd_iv.hi < 0) and !std.math.isFinite(vj.upper)) need_free_qp = true;
    }

    var dual_iv = Interval.sub(dual_const_iv, half_xqx_iv);

    if (!need_free_qp) {
        for (0..n) |j| {
            const lin_iv = sumToInterval(lin_rd_sums[j]) orelse return .{};
            const rd_iv = Interval.add(qx_iv[j], lin_iv);
            if (rd_iv.lo == 0 and rd_iv.hi == 0) continue;
            const vj = m.variables.items[j];
            var term_lo: f64 = model.inf;
            for ([2]f64{ rd_iv.lo, rd_iv.hi }) |r_val| {
                if (r_val == 0) {
                    term_lo = @min(term_lo, 0.0);
                } else if (r_val > 0) {
                    if (!std.math.isFinite(vj.lower)) return .{};
                    term_lo = @min(term_lo, Interval.mulScalar(r_val, vj.lower).lo);
                } else {
                    if (!std.math.isFinite(vj.upper)) return .{};
                    term_lo = @min(term_lo, Interval.mulScalar(r_val, vj.upper).lo);
                }
            }
            dual_iv = Interval.add(dual_iv, .{ .lo = term_lo, .hi = term_lo });
        }
    } else {
        // Decompose Q = Q_red + diag(eps) on unbounded-residual coordinates.
        // Certify Q_red PSD exactly, use x as a supporting point for Q_red,
        // and minimize each remaining scalar quadratic over the whole real line.
        const free_mask = try g.alloc(bool, n);
        defer g.free(free_mask);
        const eps_vec = try g.alloc(f64, n);
        defer g.free(eps_vec);
        @memset(free_mask, false);
        @memset(eps_vec, 0);

        for (0..n) |j| {
            const vj = m.variables.items[j];
            const lin_iv = sumToInterval(lin_rd_sums[j]) orelse return .{};
            const rd_iv = Interval.add(qx_iv[j], lin_iv);
            if ((rd_iv.hi > 0 and !std.math.isFinite(vj.lower)) or
                (rd_iv.lo < 0 and !std.math.isFinite(vj.upper)))
            {
                free_mask[j] = true;
                const pjj = p_dense[j * n + j];
                if (pjj <= 0) return .{};
                eps_vec[j] = @min(1e-4, pjj * 0.0625);
            }
        }

        const p_red = try g.dupe(f64, p_dense);
        defer g.free(p_red);

        // Try six progressively smaller diagonal subtractions. The represented
        // Q_red, not an idealized subtraction, is the matrix passed to ensurePsd.
        var psd_ok = false;
        var scale: f64 = 1.0;
        for (0..6) |_| {
            @memcpy(p_red, p_dense);
            for (0..n) |j| {
                if (free_mask[j]) p_red[j * n + j] -= scale * eps_vec[j];
            }
            if (curvature.ensurePsd(g, n, p_red)) |_| {
                for (0..n) |j| {
                    if (!free_mask[j]) continue;
                    // The actual removed curvature MUST be the EXACT difference
                    // Q[j,j] - Q_red[j,j], not the rounded subtraction request.
                    var delta = cert.Sum{};
                    delta.add(p_dense[j * n + j], 1);
                    delta.add(-p_red[j * n + j], 1);
                    eps_vec[j] = delta.exactValue() orelse return .{};
                    if (eps_vec[j] <= 0) return .{};
                }
                psd_ok = true;
                break;
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                scale *= 0.0625;
            }
        }
        if (!psd_ok) return .{};

        // Recompute `-(1/2) x^T Q_red x` and `(Q_red x + lin_rd)_j`, then bound each coordinate over `[l_j, u_j]` or `(-inf, +inf)`:
        var xqredx_iv = Interval.point(0);
        const qredx_iv = try g.alloc(Interval, n);
        defer g.free(qredx_iv);
        for (0..n) |i| {
            var rs = cert.Sum{};
            for (0..n) |j| {
                const pij = p_red[i * n + j];
                if (pij != 0) rs.add(pij, x[j]);
            }
            qredx_iv[i] = sumToInterval(rs) orelse return .{};
            if (x[i] != 0) xqredx_iv = Interval.add(xqredx_iv, Interval.scalePos(qredx_iv[i], x[i]));
        }
        dual_iv = Interval.sub(dual_const_iv, Interval.scalePos(xqredx_iv, 0.5));

        for (0..n) |j| {
            const lin_iv = sumToInterval(lin_rd_sums[j]) orelse return .{};
            const r_iv = Interval.add(qredx_iv[j], lin_iv);
            const vj = m.variables.items[j];
            if (!free_mask[j]) {
                if (r_iv.lo == 0 and r_iv.hi == 0) continue;
                var term_lo: f64 = model.inf;
                for ([2]f64{ r_iv.lo, r_iv.hi }) |rv| {
                    if (rv == 0) term_lo = @min(term_lo, 0.0) else if (rv > 0) term_lo = @min(term_lo, Interval.mulScalar(rv, vj.lower).lo) else term_lo = @min(term_lo, Interval.mulScalar(rv, vj.upper).lo);
                }
                dual_iv = Interval.add(dual_iv, .{ .lo = term_lo, .hi = term_lo });
            } else {
                // inf_t [eps_j t^2 / 2 + r_j t] = -r_j^2 / (2 eps_j).
                // Use the maximum endpoint magnitude and a downward denominator.
                const r_abs_hi = @max(@abs(r_iv.lo), @abs(r_iv.hi));
                const r_sq_hi = Interval.mulScalar(r_abs_hi, r_abs_hi).hi;
                const two_eps_lo = Interval.mulScalar(2.0, eps_vec[j]).lo;
                if (two_eps_lo <= 0 or !std.math.isFinite(r_sq_hi)) return .{};
                const quad_min_lo = -std.math.nextAfter(f64, r_sq_hi / two_eps_lo, model.inf);
                dual_iv = Interval.add(dual_iv, .{ .lo = quad_min_lo, .hi = quad_min_lo });
            }
        }
    }

    if (!std.math.isFinite(dual_iv.lo) or !std.math.isFinite(primal_min_iv.lo) or !std.math.isFinite(primal_min_iv.hi)) {
        return .{};
    }

    var exact_rat = true;
    for (cone_duals) |cd| {
        if (!checkDualConeRational(cd.kind, cd.s)) {
            exact_rat = false;
            break;
        }
    }

    return .{
        .valid = true,
        .primal_min_iv = primal_min_iv,
        .dual_min_lo = dual_iv.lo,
        .max_dual_res_hi = max_dual_res_hi,
        .exact_rational_ok = exact_rat,
    };
}
const EqOrigin = union(enum) {
    var_fixed: usize,
    row_eq: usize,
};

const IneqOrigin = union(enum) {
    var_lower: usize,
    var_upper: usize,
    row_lower: usize,
    row_upper: usize,
};

const ConeOrigin = union(enum) {
    model_cone: usize,
    extra_soc: usize,
    extra_rsoc: usize,
};

const SocBlock = struct {
    origin: ConeOrigin,
    offset: usize,
    dim: usize,
};

fn jordanMul(u: []const f64, z: []const f64, out: []f64) void {
    var dot: f64 = 0;
    for (u, z) |ui, zi| dot += ui * zi;
    out[0] = dot;
    for (1..u.len) |i| out[i] = u[0] * z[i] + z[0] * u[i];
}

fn jordanInvSolve(lam: []const f64, v: []const f64, out: []f64) void {
    var norm_sq: f64 = 0;
    var bar_dot: f64 = 0;
    for (1..lam.len) |i| {
        norm_sq += lam[i] * lam[i];
        bar_dot += lam[i] * v[i];
    }
    const det = @max(1e-30, lam[0] * lam[0] - norm_sq);
    const l0 = @max(1e-15, lam[0]);
    const w0 = (l0 * v[0] - bar_dot) / det;
    out[0] = w0;
    for (1..lam.len) |i| {
        out[i] = (v[i] - w0 * lam[i]) / l0;
    }
}

const NtBlock = struct {
    theta: f64,
    inv_theta2: f64,
    w_bar: []f64,
    lam: []f64,

    fn compute(u: []const f64, z: []const f64, w_bar: []f64, lam: []f64) NtBlock {
        const k = u.len;
        var u_sq: f64 = 0;
        var z_sq: f64 = 0;
        for (1..k) |i| {
            u_sq += u[i] * u[i];
            z_sq += z[i] * z[i];
        }
        const det_u = @sqrt(@max(1e-30, u[0] * u[0] - u_sq));
        const det_z = @sqrt(@max(1e-30, z[0] * z[0] - z_sq));
        const theta = @sqrt(det_u / det_z);
        const inv_theta2 = det_z / det_u;

        var uz_dot: f64 = (u[0] / det_u) * (z[0] / det_z);
        for (1..k) |i| uz_dot += (u[i] / det_u) * (z[i] / det_z);
        const gamma = @sqrt(@max(1e-30, 0.5 * (1.0 + uz_dot)));
        const denom = 2.0 * gamma;

        w_bar[0] = (u[0] / det_u + z[0] / det_z) / denom;
        for (1..k) |i| {
            w_bar[i] = (u[i] / det_u - z[i] / det_z) / denom;
        }
        var wb_sq: f64 = 0;
        for (1..k) |i| wb_sq += w_bar[i] * w_bar[i];
        w_bar[0] = @sqrt(1.0 + wb_sq);

        const nt = NtBlock{
            .theta = theta,
            .inv_theta2 = inv_theta2,
            .w_bar = w_bar,
            .lam = lam,
        };
        nt.applyW(z, lam);
        return nt;
    }

    fn applyW(nt: NtBlock, v: []const f64, out: []f64) void {
        const w0 = nt.w_bar[0];
        var w1_dot: f64 = 0;
        for (1..v.len) |i| w1_dot += nt.w_bar[i] * v[i];
        out[0] = nt.theta * (w0 * v[0] + w1_dot);
        const alpha = v[0] + w1_dot / (1.0 + w0);
        for (1..v.len) |i| {
            out[i] = nt.theta * (v[i] + alpha * nt.w_bar[i]);
        }
    }

    fn applyWInv(nt: NtBlock, v: []const f64, out: []f64) void {
        const inv_t = 1.0 / nt.theta;
        const w0 = nt.w_bar[0];
        var w1_dot: f64 = 0;
        for (1..v.len) |i| w1_dot += nt.w_bar[i] * v[i];
        out[0] = inv_t * (w0 * v[0] - w1_dot);
        const alpha = -v[0] + w1_dot / (1.0 + w0);
        for (1..v.len) |i| {
            out[i] = inv_t * (v[i] + alpha * nt.w_bar[i]);
        }
    }

    fn applyHInv(nt: NtBlock, v: []const f64, out: []f64) void {
        var q_dot: f64 = nt.w_bar[0] * v[0];
        for (1..v.len) |i| q_dot -= nt.w_bar[i] * v[i];
        out[0] = nt.inv_theta2 * (2.0 * q_dot * nt.w_bar[0] - v[0]);
        for (1..v.len) |i| {
            out[i] = nt.inv_theta2 * (-2.0 * q_dot * nt.w_bar[i] + v[i]);
        }
    }
};

fn maxStepSoc(u: []const f64, du: []const f64) f64 {
    @setFloatMode(.strict);
    var u_sq: f64 = 0;
    var ud_dot: f64 = 0;
    var d_sq: f64 = 0;
    for (1..u.len) |i| {
        u_sq += u[i] * u[i];
        ud_dot += u[i] * du[i];
        d_sq += du[i] * du[i];
    }
    const c0 = u[0] * u[0] - u_sq;
    if (c0 <= 0) return 0;
    var limit: f64 = 1.0;
    if (du[0] < 0) {
        const a0 = -u[0] / du[0];
        if (a0 < limit) limit = a0;
    }
    const c1 = u[0] * du[0] - ud_dot;
    const c2 = du[0] * du[0] - d_sq;
    if (@abs(c2) <= 1e-16 * (du[0] * du[0] + d_sq + 1.0)) {
        if (c1 < 0) {
            const r = -c0 / (2.0 * c1);
            if (r > 0 and r < limit) limit = r;
        }
    } else if (c2 < 0) {
        const disc = @max(0.0, c1 * c1 - c0 * c2);
        const sd = @sqrt(disc);
        const root = if (-c1 + sd > 0) c0 / (-c1 + sd) else (-c1 - sd) / c2;
        if (root > 0 and root < limit) limit = root;
    } else {
        if (c1 < 0) {
            const disc = c1 * c1 - c0 * c2;
            if (disc >= 0) {
                const sd = @sqrt(disc);
                const root = c0 / (-c1 + sd);
                if (root > 0 and root < limit) limit = root;
            }
        }
    }
    return @max(0.0, limit);
}

fn isSocInterior(u: []const f64) bool {
    if (u.len < 2 or u[0] <= 0) return false;
    var sq: f64 = 0;
    for (1..u.len) |i| sq += u[i] * u[i];
    return u[0] > @sqrt(sq);
}

const CompiledProblem = struct {
    g: Allocator,
    n: usize,
    p_dense: []f64,
    p_csc: sparse.CscMatrix,
    c_min: []f64,
    offset_min: f64,
    sign: f64,

    m_eq: usize,
    eq_origins: []EqOrigin,
    a_eq_csr: sparse.CsrMatrix,
    b_eq: []f64,

    m_ineq: usize,
    ineq_origins: []IneqOrigin,
    g_ineq_csr: sparse.CsrMatrix,
    h_ineq: []f64,

    m_soc: usize,
    soc_blocks: []SocBlock,
    f_soc_csr: sparse.CsrMatrix,
    f_soc_csc: sparse.CscMatrix,
    g_soc: []f64,

    fn deinit(cp: *CompiledProblem) void {
        const g = cp.g;
        cp.p_csc.deinit();
        g.free(cp.p_dense);
        g.free(cp.c_min);
        g.free(cp.eq_origins);
        cp.a_eq_csr.deinit();
        g.free(cp.b_eq);
        g.free(cp.ineq_origins);
        cp.g_ineq_csr.deinit();
        g.free(cp.h_ineq);
        g.free(cp.soc_blocks);
        cp.f_soc_csr.deinit();
        cp.f_soc_csc.deinit();
        g.free(cp.g_soc);
        cp.* = undefined;
    }

    fn build(g: Allocator, m: *const model.Model, extra: []const OwnedCone) !CompiledProblem {
        const n = m.variables.items.len;
        if (!std.math.isFinite(m.objective_offset)) return error.InvalidObjective;

        if (n != 0 and n > std.math.maxInt(usize) / n) return error.DimensionOverflow;
        const p_dense = try g.alloc(f64, n * n);
        var p_dense_owned = true;
        errdefer if (p_dense_owned) g.free(p_dense);
        @memset(p_dense, 0);

        for (m.quadratic.items) |e| {
            if (e.row >= n or e.col >= n or !std.math.isFinite(e.value)) return error.InvalidTerm;
            if (e.value == 0) continue;
            if (p_dense[e.row * n + e.col] != 0) return error.DuplicateQuadraticEntry;
            p_dense[e.row * n + e.col] = e.value;
        }
        try curvature.ensurePsd(g, n, p_dense);

        var p_csc = try sparse.CscMatrix.fromDense(g, n, n, p_dense);
        var p_csc_owned = true;
        errdefer if (p_csc_owned) p_csc.deinit();

        const sign: f64 = 1.0;
        const c_min = try g.alloc(f64, n);
        var c_min_owned = true;
        errdefer if (c_min_owned) g.free(c_min);

        var eq_origins: std.ArrayList(EqOrigin) = .empty;
        defer eq_origins.deinit(g);
        var eq_entries: std.ArrayList(sparse.Entry) = .empty;
        defer eq_entries.deinit(g);
        var b_eq_list: std.ArrayList(f64) = .empty;
        defer b_eq_list.deinit(g);

        var ineq_origins: std.ArrayList(IneqOrigin) = .empty;
        defer ineq_origins.deinit(g);
        var ineq_entries: std.ArrayList(sparse.Entry) = .empty;
        defer ineq_entries.deinit(g);
        var h_ineq_list: std.ArrayList(f64) = .empty;
        defer h_ineq_list.deinit(g);

        for (m.variables.items, 0..) |v, j| {
            if (!std.math.isFinite(v.cost) or std.math.isNan(v.lower) or std.math.isNan(v.upper) or
                v.lower == model.inf or v.upper == -model.inf)
            {
                return error.InvalidBounds;
            }
            if (v.lower > v.upper) return error.InfeasibleBounds;
            c_min[j] = sign * v.cost;
            if (v.lower == v.upper) {
                const r = b_eq_list.items.len;
                try eq_origins.append(g, .{ .var_fixed = j });
                try eq_entries.append(g, .{ .row = r, .col = j, .value = 1.0 });
                try b_eq_list.append(g, v.lower);
            } else {
                if (std.math.isFinite(v.lower)) {
                    const r = h_ineq_list.items.len;
                    try ineq_origins.append(g, .{ .var_lower = j });
                    try ineq_entries.append(g, .{ .row = r, .col = j, .value = -1.0 });
                    try h_ineq_list.append(g, -v.lower);
                }
                if (std.math.isFinite(v.upper)) {
                    const r = h_ineq_list.items.len;
                    try ineq_origins.append(g, .{ .var_upper = j });
                    try ineq_entries.append(g, .{ .row = r, .col = j, .value = 1.0 });
                    try h_ineq_list.append(g, v.upper);
                }
            }
        }

        for (m.constraints.items, 0..) |row, i| {
            if (std.math.isNan(row.lower) or std.math.isNan(row.upper) or
                row.lower == model.inf or row.upper == -model.inf)
            {
                return error.InvalidBounds;
            }
            if (row.lower > row.upper) return error.InfeasibleBounds;
            for (row.terms) |t| {
                if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
            }
            if (!std.math.isFinite(row.lower) and !std.math.isFinite(row.upper)) continue;

            if (row.lower == row.upper) {
                const r = b_eq_list.items.len;
                try eq_origins.append(g, .{ .row_eq = i });
                for (row.terms) |t| try eq_entries.append(g, .{ .row = r, .col = t.variable, .value = t.coefficient });
                try b_eq_list.append(g, row.lower);
            } else {
                if (std.math.isFinite(row.lower)) {
                    const r = h_ineq_list.items.len;
                    try ineq_origins.append(g, .{ .row_lower = i });
                    for (row.terms) |t| try ineq_entries.append(g, .{ .row = r, .col = t.variable, .value = -t.coefficient });
                    try h_ineq_list.append(g, -row.lower);
                }
                if (std.math.isFinite(row.upper)) {
                    const r = h_ineq_list.items.len;
                    try ineq_origins.append(g, .{ .row_upper = i });
                    for (row.terms) |t| try ineq_entries.append(g, .{ .row = r, .col = t.variable, .value = t.coefficient });
                    try h_ineq_list.append(g, row.upper);
                }
            }
        }

        var soc_blocks_list: std.ArrayList(SocBlock) = .empty;
        defer soc_blocks_list.deinit(g);
        var soc_entries: std.ArrayList(sparse.Entry) = .empty;
        defer soc_entries.deinit(g);
        var g_soc_list: std.ArrayList(f64) = .empty;
        defer g_soc_list.deinit(g);

        for (m.cones.items, 0..) |mc, ci| {
            if (mc.normal >= n or mc.tangent1 >= n or mc.tangent2 >= n or
                mc.normal == mc.tangent1 or mc.normal == mc.tangent2 or mc.tangent1 == mc.tangent2 or
                !std.math.isFinite(mc.mu) or mc.mu <= 0)
            {
                return error.InvalidCone;
            }
            const off = g_soc_list.items.len;
            try soc_blocks_list.append(g, .{ .origin = .{ .model_cone = ci }, .offset = off, .dim = 3 });
            try soc_entries.append(g, .{ .row = off + 0, .col = mc.normal, .value = mc.mu });
            try soc_entries.append(g, .{ .row = off + 1, .col = mc.tangent1, .value = 1.0 });
            try soc_entries.append(g, .{ .row = off + 2, .col = mc.tangent2, .value = 1.0 });
            try g_soc_list.appendSlice(g, &.{ 0.0, 0.0, 0.0 });
        }

        const inv_sqrt2: f64 = 1.0 / @sqrt(2.0);
        for (extra, 0..) |ec, idx| {
            const off = g_soc_list.items.len;
            const dim = ec.coords.len;
            switch (ec.kind) {
                .second_order => {
                    try soc_blocks_list.append(g, .{ .origin = .{ .extra_soc = idx }, .offset = off, .dim = dim });
                    for (ec.coords, 0..) |coord, k| {
                        for (coord.terms) |t| {
                            try soc_entries.append(g, .{ .row = off + k, .col = t.variable, .value = t.coefficient });
                        }
                        try g_soc_list.append(g, coord.offset);
                    }
                },
                .rotated_second_order => {
                    try soc_blocks_list.append(g, .{ .origin = .{ .extra_rsoc = idx }, .offset = off, .dim = dim });
                    for (ec.coords[0].terms) |t| {
                        try soc_entries.append(g, .{ .row = off + 0, .col = t.variable, .value = inv_sqrt2 * t.coefficient });
                        try soc_entries.append(g, .{ .row = off + 1, .col = t.variable, .value = inv_sqrt2 * t.coefficient });
                    }
                    for (ec.coords[1].terms) |t| {
                        try soc_entries.append(g, .{ .row = off + 0, .col = t.variable, .value = inv_sqrt2 * t.coefficient });
                        try soc_entries.append(g, .{ .row = off + 1, .col = t.variable, .value = -inv_sqrt2 * t.coefficient });
                    }
                    try g_soc_list.append(g, inv_sqrt2 * (ec.coords[0].offset + ec.coords[1].offset));
                    try g_soc_list.append(g, inv_sqrt2 * (ec.coords[0].offset - ec.coords[1].offset));
                    for (2..dim) |k| {
                        for (ec.coords[k].terms) |t| {
                            try soc_entries.append(g, .{ .row = off + k, .col = t.variable, .value = t.coefficient });
                        }
                        try g_soc_list.append(g, ec.coords[k].offset);
                    }
                },
            }
        }

        const m_eq = b_eq_list.items.len;
        const m_ineq = h_ineq_list.items.len;
        const m_soc = g_soc_list.items.len;

        const eq_orig_slice = try eq_origins.toOwnedSlice(g);
        var eq_orig_owned = true;
        errdefer if (eq_orig_owned) g.free(eq_orig_slice);

        var a_eq_csr = try sparse.CsrMatrix.init(g, m_eq, n, eq_entries.items);
        var a_eq_owned = true;
        errdefer if (a_eq_owned) a_eq_csr.deinit();

        const b_eq_slice = try b_eq_list.toOwnedSlice(g);
        var b_eq_owned = true;
        errdefer if (b_eq_owned) g.free(b_eq_slice);

        const ineq_orig_slice = try ineq_origins.toOwnedSlice(g);
        var ineq_orig_owned = true;
        errdefer if (ineq_orig_owned) g.free(ineq_orig_slice);

        var g_ineq_csr = try sparse.CsrMatrix.init(g, m_ineq, n, ineq_entries.items);
        var g_ineq_owned = true;
        errdefer if (g_ineq_owned) g_ineq_csr.deinit();

        const h_ineq_slice = try h_ineq_list.toOwnedSlice(g);
        var h_ineq_owned = true;
        errdefer if (h_ineq_owned) g.free(h_ineq_slice);

        const soc_blk_slice = try soc_blocks_list.toOwnedSlice(g);
        var soc_blk_owned = true;
        errdefer if (soc_blk_owned) g.free(soc_blk_slice);

        var f_soc_csc = try sparse.CscMatrix.init(g, m_soc, n, soc_entries.items);
        var f_csc_owned = true;
        errdefer if (f_csc_owned) f_soc_csc.deinit();

        var f_soc_csr = sparse.CsrMatrix{ .storage = try f_soc_csc.transpose(g) };
        var f_csr_owned = true;
        errdefer if (f_csr_owned) f_soc_csr.deinit();

        const g_soc_slice = try g_soc_list.toOwnedSlice(g);

        p_dense_owned = false;
        p_csc_owned = false;
        c_min_owned = false;
        eq_orig_owned = false;
        a_eq_owned = false;
        b_eq_owned = false;
        ineq_orig_owned = false;
        g_ineq_owned = false;
        h_ineq_owned = false;
        soc_blk_owned = false;
        f_csc_owned = false;
        f_csr_owned = false;

        return .{
            .g = g,
            .n = n,
            .p_dense = p_dense,
            .p_csc = p_csc,
            .c_min = c_min,
            .offset_min = sign * m.objective_offset,
            .sign = sign,
            .m_eq = m_eq,
            .eq_origins = eq_orig_slice,
            .a_eq_csr = a_eq_csr,
            .b_eq = b_eq_slice,
            .m_ineq = m_ineq,
            .ineq_origins = ineq_orig_slice,
            .g_ineq_csr = g_ineq_csr,
            .h_ineq = h_ineq_slice,
            .m_soc = m_soc,
            .soc_blocks = soc_blk_slice,
            .f_soc_csr = f_soc_csr,
            .f_soc_csc = f_soc_csc,
            .g_soc = g_soc_slice,
        };
    }
};

fn csrMulAddTranspose(csr: sparse.CsrMatrix, y: []const f64, scale: f64, out: []f64) void {
    const st = csr.storage;
    for (0..st.cols) |r| {
        const yr = scale * y[r];
        if (yr == 0) continue;
        for (st.ptr[r]..st.ptr[r + 1]) |k| {
            out[st.index[k]] += st.value[k] * yr;
        }
    }
}

const KktFactor = struct {
    g: Allocator,
    dim: usize,
    n: usize,
    m_eq: usize,
    m_soc: usize,
    dense_kkt: []f64,
    ldlt: sparse.SparseLdlt,

    fn deinit(kf: *KktFactor) void {
        kf.ldlt.deinit();
        kf.g.free(kf.dense_kkt);
        kf.* = undefined;
    }

    /// Assembles the strictly quasi-definite KKT matrix (`(n + m_eq + m_soc) x (n + m_eq + m_soc)`):
    ///   `[ P + reg_p I + G^T D G,   A_eq^T,       -F_soc^T     ]`
    ///   `[ A_eq,                   -reg_d I,       0           ]`
    ///   `[ -F_soc,                  0,       -(H_soc + reg_d I)]`
    /// The regularized blocks are strictly quasi-definite in exact arithmetic.
    /// Keeping cone duals in the augmented system avoids forming H_soc^{-1}.
    /// Floating-point pivots can still fail; regularization retries are bounded.
    /// SparseLdlt stores compressed factors but uses dense numeric workspace.
    fn assemble(
        g: Allocator,
        cp: *const CompiledProblem,
        d_ineq: []const f64,
        nt_blocks: []const NtBlock,
        reg_p: f64,
        reg_d: f64,
    ) !KktFactor {
        const n = cp.n;
        const m_eq = cp.m_eq;
        const m_soc = cp.m_soc;
        const dim = n + m_eq + m_soc;
        if (dim != 0 and dim > std.math.maxInt(usize) / dim) return error.DimensionOverflow;

        const mat = try g.alloc(f64, dim * dim);
        var mat_owned = true;
        errdefer if (mat_owned) g.free(mat);
        @memset(mat, 0);

        for (0..n) |i| {
            @memcpy(mat[i * dim .. i * dim + n], cp.p_dense[i * n .. i * n + n]);
            mat[i * dim + i] += reg_p;
        }

        const g_st = cp.g_ineq_csr.storage;
        for (0..cp.m_ineq) |r| {
            const dr = d_ineq[r];
            if (dr == 0) continue;
            const start = g_st.ptr[r];
            const end = g_st.ptr[r + 1];
            for (start..end) |ki| {
                const i = g_st.index[ki];
                const vi = dr * g_st.value[ki];
                for (start..end) |kj| {
                    const j = g_st.index[kj];
                    mat[i * dim + j] += vi * g_st.value[kj];
                }
            }
        }

        for (0..n) |i| {
            for (i + 1..n) |j| {
                const avg = 0.5 * (mat[i * dim + j] + mat[j * dim + i]);
                mat[i * dim + j] = avg;
                mat[j * dim + i] = avg;
            }
        }

        const eq_st = cp.a_eq_csr.storage;
        for (0..m_eq) |r| {
            const row_idx = n + r;
            for (eq_st.ptr[r]..eq_st.ptr[r + 1]) |k| {
                const col_idx = eq_st.index[k];
                const val = eq_st.value[k];
                mat[row_idx * dim + col_idx] = val;
                mat[col_idx * dim + row_idx] = val;
            }
            mat[row_idx * dim + row_idx] = -reg_d;
        }

        // SOC block `-F_soc` (bottom-left), `-F_soc^T` (top-right), and `-(H_c + reg_d I)` (bottom-right):
        // Recall `H_c = theta^2 * (2 w_bar w_bar^T - J)` where `J = diag(1, -1, ..., -1)`.
        const soc_base = n + m_eq;
        const f_st = cp.f_soc_csr.storage;
        for (0..m_soc) |r| {
            const row_idx = soc_base + r;
            for (f_st.ptr[r]..f_st.ptr[r + 1]) |k| {
                const col_idx = f_st.index[k];
                const val = -f_st.value[k];
                mat[row_idx * dim + col_idx] = val;
                mat[col_idx * dim + row_idx] = val;
            }
        }
        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const t2 = nt.theta * nt.theta;
            for (0..blk.dim) |i| {
                const ri = soc_base + blk.offset + i;
                for (0..blk.dim) |j| {
                    const cj = soc_base + blk.offset + j;
                    var hij = 2.0 * t2 * nt.w_bar[i] * nt.w_bar[j];
                    if (i == j) {
                        hij += if (i == 0) -t2 else t2;
                        hij += reg_d;
                    }
                    mat[ri * dim + cj] = -hij;
                }
                // Symmetrize block:
                for (0..i) |j| {
                    const cj = soc_base + blk.offset + j;
                    const avg = 0.5 * (mat[ri * dim + cj] + mat[cj * dim + ri]);
                    mat[ri * dim + cj] = avg;
                    mat[cj * dim + ri] = avg;
                }
            }
        }

        var csc = try sparse.CscMatrix.fromDense(g, dim, dim, mat);
        defer csc.deinit();
        const ldlt = try sparse.SparseLdlt.factor(g, csc);

        mat_owned = false;
        return .{
            .g = g,
            .dim = dim,
            .n = n,
            .m_eq = m_eq,
            .m_soc = m_soc,
            .dense_kkt = mat,
            .ldlt = ldlt,
        };
    }

    fn solveRefined(kf: *const KktFactor, rhs: []const f64, sol: []f64, work_res: []f64, work_corr: []f64) !void {
        if (kf.dim == 0) return;
        try kf.ldlt.solve(rhs, sol);
        for (0..2) |_| {
            for (0..kf.dim) |i| {
                var acc: f64 = 0;
                const row = kf.dense_kkt[i * kf.dim .. (i + 1) * kf.dim];
                for (row, sol) |aij, xj| acc += aij * xj;
                work_res[i] = rhs[i] - acc;
            }
            try kf.ldlt.solve(work_res, work_corr);
            for (sol, work_corr) |*si, ci| {
                if (std.math.isFinite(ci)) si.* += ci;
            }
        }
    }
};

fn solveKktStep(
    cp: *const CompiledProblem,
    kf: *const KktFactor,
    s_p: []const f64,
    z_p: []const f64,
    nt_blocks: []const NtBlock,
    rhs_dual: []const f64,
    rhs_eq: []const f64,
    rhs_ineq: []const f64,
    rhs_soc: []const f64,
    rhs_comp_p: []const f64,
    rhs_comp_soc: []const f64,
    dx: []f64,
    dy: []f64,
    ds_p: []f64,
    dz_p: []f64,
    du_soc: []f64,
    dz_soc: []f64,
    kkt_rhs: []f64,
    kkt_sol: []f64,
    kkt_w1: []f64,
    kkt_w2: []f64,
    soc_tmp1: []f64,
    _: []f64,
) !void {
    const n = cp.n;
    const m_eq = cp.m_eq;
    const m_soc = cp.m_soc;
    const soc_base = n + m_eq;

    @memcpy(kkt_rhs[0..n], rhs_dual);
    @memcpy(kkt_rhs[n .. n + m_eq], rhs_eq);

    for (0..cp.m_ineq) |i| {
        dz_p[i] = (rhs_comp_p[i] - z_p[i] * rhs_ineq[i]) / s_p[i];
    }
    csrMulAddTranspose(cp.g_ineq_csr, dz_p, -1.0, kkt_rhs[0..n]);

    // Bottom block equation: `-F_soc dx - H_soc dz_soc = rhs_soc - W_soc rhs_comp_soc`
    // (since `-F_soc dx + du_soc = rhs_soc` and `H_soc dz_soc + du_soc = W_soc rhs_comp_soc` => `-F_soc dx - H_soc dz_soc = rhs_soc - W_soc rhs_comp_soc`!).
    for (cp.soc_blocks, nt_blocks) |blk, nt| {
        const sl = blk.offset;
        const el = sl + blk.dim;
        nt.applyW(rhs_comp_soc[sl..el], soc_tmp1[sl..el]);
        for (sl..el) |k| kkt_rhs[soc_base + k] = rhs_soc[k] - soc_tmp1[k];
    }

    try kf.solveRefined(kkt_rhs, kkt_sol, kkt_w1, kkt_w2);
    @memcpy(dx, kkt_sol[0..n]);
    @memcpy(dy, kkt_sol[n .. n + m_eq]);
    @memcpy(dz_soc, kkt_sol[soc_base .. soc_base + m_soc]);

    try cp.g_ineq_csr.spmv(dx, ds_p);
    for (0..cp.m_ineq) |i| {
        ds_p[i] = rhs_ineq[i] - ds_p[i];
        dz_p[i] = (rhs_comp_p[i] - z_p[i] * ds_p[i]) / s_p[i];
    }

    // Recover `du_soc = rhs_soc + F_soc dx` so primal linear feasibility `-F_soc dx + du_soc = rhs_soc` is satisfied identically!
    try cp.f_soc_csr.spmv(dx, du_soc);
    for (0..m_soc) |k| du_soc[k] += rhs_soc[k];
}

fn tryBuildCertificate(
    g: Allocator,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    cp: *const CompiledProblem,
    x_in: []const f64,
    y_eq: []const f64,
    z_p: []const f64,
    z_soc: []const f64,
    tol: f64,
) !?BarrierCertificate {
    @setFloatMode(.strict);
    const n = cp.n;
    const m_rows = src_snap.constraints.items.len;
    const n_mc = src_snap.cones.items.len;
    const total_cones = n_mc + extra_snap.len;

    if (!allFinite(x_in) or !allFinite(y_eq) or !allFinite(z_p) or !allFinite(z_soc)) return null;

    var src_copy = try src_snap.clone(g);
    var src_copy_owned = true;
    defer if (src_copy_owned) src_copy.deinit();

    const extra_copy = try g.alloc(OwnedCone, extra_snap.len);
    var extra_init: usize = 0;
    var extra_copy_owned = true;
    defer if (extra_copy_owned) {
        for (extra_copy[0..extra_init]) |*ec| ec.deinit(g);
        g.free(extra_copy);
    };
    for (extra_snap, 0..) |ec, idx| {
        const coords = try g.alloc(OwnedCoord, ec.coords.len);
        var coords_owned = true;
        var c_init: usize = 0;
        errdefer if (coords_owned) {
            for (coords[0..c_init]) |co| g.free(co.terms);
            g.free(coords);
        };
        for (ec.coords, 0..) |co, k| {
            coords[k] = .{ .terms = try g.dupe(model.Term, co.terms), .offset = co.offset };
            c_init += 1;
        }
        extra_copy[idx] = .{ .kind = ec.kind, .coords = coords };
        coords_owned = false;
        extra_init += 1;
    }

    const x = try g.dupe(f64, x_in);
    var x_owned = true;
    defer if (x_owned) g.free(x);
    for (src_copy.variables.items, x) |v, *xv| {
        if (std.math.isFinite(v.lower) and xv.* < v.lower and v.lower - xv.* <= 0.5 * tol) xv.* = v.lower;
        if (std.math.isFinite(v.upper) and xv.* > v.upper and xv.* - v.upper <= 0.5 * tol) xv.* = v.upper;
    }

    const y_row_lower = try g.alloc(f64, m_rows);
    var yrl_owned = true;
    defer if (yrl_owned) g.free(y_row_lower);
    @memset(y_row_lower, 0);

    const y_row_upper = try g.alloc(f64, m_rows);
    var yru_owned = true;
    defer if (yru_owned) g.free(y_row_upper);
    @memset(y_row_upper, 0);

    const z_lower = try g.alloc(f64, n);
    var zl_owned = true;
    defer if (zl_owned) g.free(z_lower);
    @memset(z_lower, 0);

    const z_upper = try g.alloc(f64, n);
    var zu_owned = true;
    defer if (zu_owned) g.free(z_upper);
    @memset(z_upper, 0);

    for (cp.eq_origins, y_eq) |orig, yv| {
        const lag_y = -yv;
        switch (orig) {
            .var_fixed => |j| {
                if (lag_y >= 0) z_lower[j] += lag_y else z_upper[j] += -lag_y;
            },
            .row_eq => |r| {
                if (lag_y >= 0) y_row_lower[r] += lag_y else y_row_upper[r] += -lag_y;
            },
        }
    }

    for (cp.ineq_origins, z_p) |orig, zv| {
        const pos_z = @max(0.0, zv);
        switch (orig) {
            .var_lower => |j| z_lower[j] += pos_z,
            .var_upper => |j| z_upper[j] += pos_z,
            .row_lower => |r| y_row_lower[r] += pos_z,
            .row_upper => |r| y_row_upper[r] += pos_z,
        }
    }

    const cone_duals = try g.alloc(ConeDual, total_cones);
    var cd_init: usize = 0;
    var cd_owned = true;
    defer if (cd_owned) {
        for (cone_duals[0..cd_init]) |cd| g.free(cd.s);
        g.free(cone_duals);
    };

    const inv_sqrt2: f64 = 1.0 / @sqrt(2.0);
    for (cp.soc_blocks) |blk| {
        const z_slice = z_soc[blk.offset .. blk.offset + blk.dim];
        const s_vec = try g.alloc(f64, blk.dim);
        var s_vec_owned = true;
        errdefer if (s_vec_owned) g.free(s_vec);
        const kind: ConeKind = switch (blk.origin) {
            .model_cone, .extra_soc => .second_order,
            .extra_rsoc => .rotated_second_order,
        };
        switch (blk.origin) {
            .model_cone, .extra_soc => {
                @memcpy(s_vec, z_slice);
            },
            .extra_rsoc => {
                s_vec[0] = inv_sqrt2 * (z_slice[0] + z_slice[1]);
                s_vec[1] = inv_sqrt2 * (z_slice[0] - z_slice[1]);
                for (2..blk.dim) |k| s_vec[k] = z_slice[k];
            },
        }
        projectDualConeExact(kind, s_vec);
        const dst_idx: usize = switch (blk.origin) {
            .model_cone => |ci| ci,
            .extra_soc => |ei| n_mc + ei,
            .extra_rsoc => |ei| n_mc + ei,
        };
        cone_duals[dst_idx] = .{ .kind = kind, .s = s_vec };
        s_vec_owned = false;
        cd_init += 1;
    }

    var max_p_viol: f64 = 0;
    for (src_copy.variables.items, x) |v, xv| {
        if (std.math.isFinite(v.lower)) max_p_viol = @max(max_p_viol, Interval.sub(Interval.point(v.lower), Interval.point(xv)).hi);
        if (std.math.isFinite(v.upper)) max_p_viol = @max(max_p_viol, Interval.sub(Interval.point(xv), Interval.point(v.upper)).hi);
    }
    for (src_copy.constraints.items) |r| {
        var act = cert.Sum{};
        for (r.terms) |t| act.add(t.coefficient, x[t.variable]);
        const iv = sumToInterval(act) orelse return null;
        if (std.math.isFinite(r.lower)) max_p_viol = @max(max_p_viol, Interval.sub(Interval.point(r.lower), iv).hi);
        if (std.math.isFinite(r.upper)) max_p_viol = @max(max_p_viol, Interval.sub(iv, Interval.point(r.upper)).hi);
    }
    for (src_copy.cones.items) |mc| {
        var normal_sum = cert.Sum{};
        normal_sum.add(mc.mu, x[mc.normal]);
        const normal_iv = sumToInterval(normal_sum) orelse return null;
        const viol = conePrimalViolationOutward(.second_order, &.{ normal_iv, Interval.point(x[mc.tangent1]), Interval.point(x[mc.tangent2]) });
        max_p_viol = @max(max_p_viol, viol);
    }
    for (extra_copy) |ec| {
        const u_ivs = try g.alloc(Interval, ec.coords.len);
        defer g.free(u_ivs);
        for (ec.coords, 0..) |coord, k| {
            var s = cert.Sum{};
            s.add(coord.offset, 1);
            for (coord.terms) |t| s.add(t.coefficient, x[t.variable]);
            u_ivs[k] = sumToInterval(s) orelse return null;
        }
        max_p_viol = @max(max_p_viol, conePrimalViolationOutward(ec.kind, u_ivs));
    }
    if (max_p_viol > tol) return null;

    const metrics = try computeCertifiedBounds(g, &src_copy, cp.p_dense, extra_copy, x, y_row_lower, y_row_upper, z_lower, z_upper, cone_duals);
    if (!metrics.valid) return null;

    var p_obj: f64 = 0.5 * (metrics.primal_min_iv.lo + metrics.primal_min_iv.hi);
    if (p_obj < metrics.primal_min_iv.lo) p_obj = metrics.primal_min_iv.lo;
    if (p_obj > metrics.primal_min_iv.hi) p_obj = metrics.primal_min_iv.hi;
    const d_bound: f64 = metrics.dual_min_lo;
    const gap_hi: f64 = @max(0.0, Interval.sub(metrics.primal_min_iv, .{ .lo = d_bound, .hi = d_bound }).hi);
    const src_obj: f64 = if (src_copy.objective_sense == .minimize) p_obj else -p_obj;
    const src_db: f64 = if (src_copy.objective_sense == .minimize) d_bound else -d_bound;

    if (gap_hi > tol) return null;

    src_copy_owned = false;
    extra_copy_owned = false;
    x_owned = false;
    yrl_owned = false;
    yru_owned = false;
    zl_owned = false;
    zu_owned = false;
    cd_owned = false;

    var bc = BarrierCertificate{
        .allocator = g,
        .source = src_copy,
        .extra_cones = extra_copy,
        .x = x,
        .y_row_lower = y_row_lower,
        .y_row_upper = y_row_upper,
        .z_lower = z_lower,
        .z_upper = z_upper,
        .cone_duals = cone_duals,
        .primal_objective = p_obj,
        .certified_dual_bound = d_bound,
        .source_objective = src_obj,
        .source_dual_bound = src_db,
        .certified_duality_gap = gap_hi,
        .max_primal_violation = max_p_viol,
        .max_dual_residual = metrics.max_dual_res_hi,
        .exact_rational_certified = metrics.exact_rational_ok,
    };
    var bc_owned = true;
    defer if (bc_owned) bc.deinit();

    const tmp_extra = try g.alloc(ConicConstraint, extra_snap.len);
    defer g.free(tmp_extra);
    const tmp_coords = try g.alloc([]AffineExpr, extra_snap.len);
    var tc_init: usize = 0;
    defer {
        for (tmp_coords[0..tc_init]) |sl| g.free(sl);
        g.free(tmp_coords);
    }
    for (extra_snap, 0..) |ec, idx| {
        const ae = try g.alloc(AffineExpr, ec.coords.len);
        tc_init += 1;
        tmp_coords[idx] = ae;
        for (ec.coords, 0..) |co, k| ae[k] = .{ .terms = co.terms, .offset = co.offset };
        tmp_extra[idx] = .{ .kind = ec.kind, .coords = ae };
    }

    if (!(try bc.verify(&bc.source, tmp_extra, tol))) return null;
    bc_owned = false;
    return bc;
}

pub fn solve(m: *const model.Model, options: Options) !Solution {
    return solveWithStats(m.allocator, m, options, null);
}

pub fn solveWithStats(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    if (stats) |s| s.calls += 1;

    if (!std.math.isFinite(options.tolerance) or options.tolerance <= 0 or
        !std.math.isFinite(options.regularization) or options.regularization <= 0)
    {
        if (stats) |s| s.rejected_source += 1;
        return error.InvalidOptions;
    }

    var src_snap = m.clone(g) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer src_snap.deinit();

    const n = src_snap.variables.items.len;
    const extra_snap = cloneExtraCones(g, options.conic_constraints, n) catch |err| {
        if (err != error.OutOfMemory) {
            if (stats) |s| s.rejected_source += 1;
        }
        return err;
    };
    defer {
        for (extra_snap) |*ec| ec.deinit(g);
        g.free(extra_snap);
    }

    var guard = ClockGuard{
        .original = m,
        .snapshot = &src_snap,
        .extra_live = options.conic_constraints,
        .extra_snap = extra_snap,
        .n = n,
        .clock = options.clock,
    };
    var guarded_options = options;
    if (options.clock != null) {
        guarded_options.clock = .{ .context = &guard, .now = ClockGuard.now };
    }

    var result = solveWithStatsInternal(g, m, &src_snap, extra_snap, n, guarded_options, &guard, stats) catch |err| {
        if (err == error.SourceMutated) return error.SourceMutated;
        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }
        return err;
    };
    errdefer result.deinit();
    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }
    return result;
}

fn solveWithStatsInternal(
    g: Allocator,
    m: *const model.Model,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    n: usize,
    options: Options,
    guard: *ClockGuard,
    stats: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    const start = stamp(options);

    var cp = CompiledProblem.build(g, src_snap, extra_snap) catch |err| {
        if (stats) |s| {
            s.solve_ns +|= elapsed(options, start);
            if (err != error.OutOfMemory) s.rejected_source += 1;
        }
        if (!guard.check()) {
            if (err == error.OutOfMemory) {
                if (stats) |s| s.rejected_source += 1;
            }
            return error.SourceMutated;
        }
        return err;
    };
    defer cp.deinit();

    const x = try g.alloc(f64, n);
    var x_owned = true;
    errdefer if (x_owned) g.free(x);

    const y_eq = try g.alloc(f64, cp.m_eq);
    defer g.free(y_eq);
    @memset(y_eq, 0);

    const s_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(s_p);
    const z_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(z_p);

    const u_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(u_soc);
    const z_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(z_soc);

    for (src_snap.variables.items, 0..) |v, j| {
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper)) {
            x[j] = 0.5 * (v.lower + v.upper);
        } else if (std.math.isFinite(v.lower)) {
            x[j] = v.lower + 1.0;
        } else if (std.math.isFinite(v.upper)) {
            x[j] = v.upper - 1.0;
        } else {
            x[j] = 0.0;
        }
    }

    try cp.g_ineq_csr.spmv(x, s_p);
    for (0..cp.m_ineq) |i| {
        const raw = cp.h_ineq[i] - s_p[i];
        s_p[i] = if (raw > 1.0) raw else 1.0;
        z_p[i] = 1.0;
    }

    try cp.f_soc_csr.spmv(x, u_soc);
    for (0..cp.m_soc) |k| u_soc[k] += cp.g_soc[k];
    for (cp.soc_blocks) |blk| {
        const u_b = u_soc[blk.offset .. blk.offset + blk.dim];
        const z_b = z_soc[blk.offset .. blk.offset + blk.dim];
        var tail_sq: f64 = 0;
        for (1..blk.dim) |i| tail_sq += u_b[i] * u_b[i];
        const tail_norm = @sqrt(tail_sq);
        if (u_b[0] < tail_norm + 1.0) u_b[0] = tail_norm + 1.0;
        z_b[0] = 1.0;
        @memset(z_b[1..], 0);
    }

    const d_ineq = try g.alloc(f64, cp.m_ineq);
    defer g.free(d_ineq);
    const nt_blocks = try g.alloc(NtBlock, cp.soc_blocks.len);
    defer g.free(nt_blocks);
    const w_bar_buf = try g.alloc(f64, cp.m_soc);
    defer g.free(w_bar_buf);
    const lam_buf = try g.alloc(f64, cp.m_soc);
    defer g.free(lam_buf);

    const r_dual = try g.alloc(f64, n);
    defer g.free(r_dual);
    const r_eq = try g.alloc(f64, cp.m_eq);
    defer g.free(r_eq);
    const r_ineq = try g.alloc(f64, cp.m_ineq);
    defer g.free(r_ineq);
    const r_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(r_soc);
    const r_comp_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(r_comp_p);
    const r_comp_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(r_comp_soc);

    const dx_aff = try g.alloc(f64, n);
    defer g.free(dx_aff);
    const dy_aff = try g.alloc(f64, cp.m_eq);
    defer g.free(dy_aff);
    const ds_p_aff = try g.alloc(f64, cp.m_ineq);
    defer g.free(ds_p_aff);
    const dz_p_aff = try g.alloc(f64, cp.m_ineq);
    defer g.free(dz_p_aff);
    const du_soc_aff = try g.alloc(f64, cp.m_soc);
    defer g.free(du_soc_aff);
    const dz_soc_aff = try g.alloc(f64, cp.m_soc);
    defer g.free(dz_soc_aff);

    const dx = try g.alloc(f64, n);
    defer g.free(dx);
    const dy = try g.alloc(f64, cp.m_eq);
    defer g.free(dy);
    const ds_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(ds_p);
    const dz_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(dz_p);
    const du_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(du_soc);
    const dz_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(dz_soc);

    const kkt_dim = n + cp.m_eq + cp.m_soc;
    const kkt_rhs = try g.alloc(f64, kkt_dim);
    defer g.free(kkt_rhs);
    const kkt_sol = try g.alloc(f64, kkt_dim);
    defer g.free(kkt_sol);
    const kkt_w1 = try g.alloc(f64, kkt_dim);
    defer g.free(kkt_w1);
    const kkt_w2 = try g.alloc(f64, kkt_dim);
    defer g.free(kkt_w2);
    const soc_tmp1 = try g.alloc(f64, cp.m_soc);
    defer g.free(soc_tmp1);
    const soc_tmp2 = try g.alloc(f64, cp.m_soc);
    defer g.free(soc_tmp2);

    const barrier_degree = cp.m_ineq + cp.soc_blocks.len;
    var status: Status = .iteration_limit;
    var iter: usize = 0;
    var last_p_res: f64 = model.inf;
    var last_d_res: f64 = model.inf;
    var final_cert: ?BarrierCertificate = null;
    var final_cert_owned = true;
    errdefer if (final_cert_owned) {
        if (final_cert) |*fc| fc.deinit();
    };

    for (cp.c_min) |cv| if (@abs(cv) > 1e150) return error.NumericOverflow;
    for (cp.b_eq) |bv| if (@abs(bv) > 1e150) return error.NumericOverflow;
    for (cp.h_ineq) |hv| if (@abs(hv) > 1e150) return error.NumericOverflow;
    for (cp.g_soc) |gv| if (@abs(gv) > 1e150) return error.NumericOverflow;

    while (iter <= options.max_iterations) : (iter += 1) {
        if (budgetExceeded(options, start)) {
            status = .time_limit;
            break;
        }

        try cp.p_csc.spmv(x, r_dual);
        for (0..n) |j| r_dual[j] += cp.c_min[j];
        csrMulAddTranspose(cp.a_eq_csr, y_eq, 1.0, r_dual);
        csrMulAddTranspose(cp.g_ineq_csr, z_p, 1.0, r_dual);
        csrMulAddTranspose(cp.f_soc_csr, z_soc, -1.0, r_dual);
        var d_res: f64 = 0;
        for (r_dual) |*v| {
            if (!std.math.isFinite(v.*)) return error.NumericOverflow;
            d_res = @max(d_res, @abs(v.*));
            v.* = -v.*;
        }

        try cp.a_eq_csr.spmv(x, r_eq);
        var p_res: f64 = 0;
        for (0..cp.m_eq) |i| {
            r_eq[i] = cp.b_eq[i] - r_eq[i];
            if (!std.math.isFinite(r_eq[i])) return error.NumericOverflow;
            p_res = @max(p_res, @abs(r_eq[i]));
        }

        try cp.g_ineq_csr.spmv(x, r_ineq);
        for (0..cp.m_ineq) |i| {
            r_ineq[i] = cp.h_ineq[i] - r_ineq[i] - s_p[i];
            if (!std.math.isFinite(r_ineq[i])) return error.NumericOverflow;
            p_res = @max(p_res, @abs(r_ineq[i]));
        }

        try cp.f_soc_csr.spmv(x, r_soc);
        for (0..cp.m_soc) |k| {
            r_soc[k] = cp.g_soc[k] + r_soc[k] - u_soc[k];
            if (!std.math.isFinite(r_soc[k])) return error.NumericOverflow;
            p_res = @max(p_res, @abs(r_soc[k]));
        }

        var comp_sum: f64 = 0;
        for (s_p, z_p) |si, zi| comp_sum += si * zi;
        for (u_soc, z_soc) |ui, zi| comp_sum += ui * zi;
        if (!std.math.isFinite(comp_sum)) return error.NumericOverflow;
        const mu: f64 = if (barrier_degree > 0) comp_sum / @as(f64, @floatFromInt(barrier_degree)) else 0.0;

        last_p_res = p_res;
        last_d_res = d_res;

        if (p_res <= options.tolerance and (d_res <= options.tolerance * 10.0 or comp_sum <= options.tolerance)) {
            const v_start = stamp(options);
            const maybe_cert = try tryBuildCertificate(g, src_snap, extra_snap, &cp, x, y_eq, z_p, z_soc, options.tolerance);
            if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
            if (maybe_cert) |cert_val| {
                if (!guard.check()) {
                    var dropped = cert_val;
                    dropped.deinit();
                    break;
                }
                final_cert = cert_val;
                status = .optimal;
                break;
            }
        }
        if (iter == options.max_iterations) {
            status = .iteration_limit;
            break;
        }

        for (0..cp.m_ineq) |i| {
            d_ineq[i] = @min(1e15, @max(1e-15, z_p[i] / s_p[i]));
        }
        for (cp.soc_blocks, 0..) |blk, bi| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt_blocks[bi] = NtBlock.compute(u_soc[sl..el], z_soc[sl..el], w_bar_buf[sl..el], lam_buf[sl..el]);
        }

        const base_reg = @max(options.regularization, 1e-13 * (1.0 + p_res + d_res));
        var kkt_opt: ?KktFactor = null;
        var reg_scale: f64 = 1.0;
        while (reg_scale <= 1e8) : (reg_scale *= 100.0) {
            if (stats) |s| s.kkt_factorizations += 1;
            kkt_opt = KktFactor.assemble(g, &cp, d_ineq, nt_blocks, base_reg * reg_scale, base_reg * reg_scale) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                continue;
            };
            break;
        }
        var kf = kkt_opt orelse {
            status = .numerical_limit;
            break;
        };
        defer kf.deinit();

        if (barrier_degree == 0) {
            solveKktStep(
                &cp,
                &kf,
                s_p,
                z_p,
                nt_blocks,
                r_dual,
                r_eq,
                r_ineq,
                r_soc,
                r_comp_p,
                r_comp_soc,
                dx,
                dy,
                ds_p,
                dz_p,
                du_soc,
                dz_soc,
                kkt_rhs,
                kkt_sol,
                kkt_w1,
                kkt_w2,
                soc_tmp1,
                soc_tmp2,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                status = .numerical_limit;
                break;
            };
            for (x, dx) |*xi, dxi| xi.* += dxi;
            for (y_eq, dy) |*yi, dyi| yi.* += dyi;
            continue;
        }

        for (0..cp.m_ineq) |i| r_comp_p[i] = -s_p[i] * z_p[i];
        for (0..cp.m_soc) |k| r_comp_soc[k] = -lam_buf[k];

        solveKktStep(
            &cp,
            &kf,
            s_p,
            z_p,
            nt_blocks,
            r_dual,
            r_eq,
            r_ineq,
            r_soc,
            r_comp_p,
            r_comp_soc,
            dx_aff,
            dy_aff,
            ds_p_aff,
            dz_p_aff,
            du_soc_aff,
            dz_soc_aff,
            kkt_rhs,
            kkt_sol,
            kkt_w1,
            kkt_w2,
            soc_tmp1,
            soc_tmp2,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            status = .numerical_limit;
            break;
        };

        var alpha_p_aff: f64 = 1.0;
        var alpha_d_aff: f64 = 1.0;
        for (0..cp.m_ineq) |i| {
            if (ds_p_aff[i] < 0) alpha_p_aff = @min(alpha_p_aff, -s_p[i] / ds_p_aff[i]);
            if (dz_p_aff[i] < 0) alpha_d_aff = @min(alpha_d_aff, -z_p[i] / dz_p_aff[i]);
        }
        for (cp.soc_blocks) |blk| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            alpha_p_aff = @min(alpha_p_aff, maxStepSoc(u_soc[sl..el], du_soc_aff[sl..el]));
            alpha_d_aff = @min(alpha_d_aff, maxStepSoc(z_soc[sl..el], dz_soc_aff[sl..el]));
        }

        var comp_aff: f64 = 0;
        for (0..cp.m_ineq) |i| {
            comp_aff += (s_p[i] + alpha_p_aff * ds_p_aff[i]) * (z_p[i] + alpha_d_aff * dz_p_aff[i]);
        }
        for (0..cp.m_soc) |k| {
            comp_aff += (u_soc[k] + alpha_p_aff * du_soc_aff[k]) * (z_soc[k] + alpha_d_aff * dz_soc_aff[k]);
        }
        const mu_aff = @max(0.0, comp_aff / @as(f64, @floatFromInt(barrier_degree)));
        const ratio = if (mu > 1e-30) @min(1.0, mu_aff / mu) else 0.0;
        const sigma = @max(1e-4, @min(0.95, ratio * ratio * ratio));
        const target_mu = sigma * mu;

        for (0..cp.m_ineq) |i| {
            r_comp_p[i] = target_mu - s_p[i] * z_p[i] - ds_p_aff[i] * dz_p_aff[i];
        }
        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt.applyWInv(du_soc_aff[sl..el], soc_tmp1[sl..el]);
            nt.applyW(dz_soc_aff[sl..el], soc_tmp2[sl..el]);
            jordanMul(soc_tmp1[sl..el], soc_tmp2[sl..el], r_comp_soc[sl..el]);
            const damp: f64 = if (alpha_p_aff > 0.05 and alpha_d_aff > 0.05) 1.0 else 0.25;
            soc_tmp1[sl] = target_mu - damp * r_comp_soc[sl];
            for (sl + 1..el) |k| soc_tmp1[k] = -damp * r_comp_soc[k];
            jordanInvSolve(lam_buf[sl..el], soc_tmp1[sl..el], r_comp_soc[sl..el]);
            for (sl..el) |k| r_comp_soc[k] -= lam_buf[k];
        }

        solveKktStep(
            &cp,
            &kf,
            s_p,
            z_p,
            nt_blocks,
            r_dual,
            r_eq,
            r_ineq,
            r_soc,
            r_comp_p,
            r_comp_soc,
            dx,
            dy,
            ds_p,
            dz_p,
            du_soc,
            dz_soc,
            kkt_rhs,
            kkt_sol,
            kkt_w1,
            kkt_w2,
            soc_tmp1,
            soc_tmp2,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            status = .numerical_limit;
            break;
        };

        var alpha_max: f64 = 1.0;
        for (0..cp.m_ineq) |i| {
            if (ds_p[i] < 0) alpha_max = @min(alpha_max, -s_p[i] / ds_p_aff_or_step(ds_p[i]));
            if (dz_p[i] < 0) alpha_max = @min(alpha_max, -z_p[i] / dz_p[i]);
        }
        for (cp.soc_blocks) |blk| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            alpha_max = @min(alpha_max, maxStepSoc(u_soc[sl..el], du_soc[sl..el]));
            alpha_max = @min(alpha_max, maxStepSoc(z_soc[sl..el], dz_soc[sl..el]));
        }

        const tau: f64 = if (mu < 1e-4) 0.995 else 0.985;
        var alpha = @min(1.0, tau * alpha_max);

        var backtrack: usize = 0;
        while (backtrack < 20) : (backtrack += 1) {
            var ok = true;
            for (cp.soc_blocks) |blk| {
                const sl = blk.offset;
                const el = sl + blk.dim;
                for (sl..el) |k| {
                    soc_tmp1[k] = u_soc[k] + alpha * du_soc[k];
                    soc_tmp2[k] = z_soc[k] + alpha * dz_soc[k];
                }
                if (!isSocInterior(soc_tmp1[sl..el]) or !isSocInterior(soc_tmp2[sl..el])) {
                    ok = false;
                    break;
                }
            }
            if (ok) break;
            alpha *= 0.5;
        }
        if (alpha <= 1e-15) {
            status = .numerical_limit;
            break;
        }

        for (x, dx) |*xi, dxi| xi.* += alpha * dxi;
        for (y_eq, dy) |*yi, dyi| yi.* += alpha * dyi;
        for (s_p, ds_p) |*si, dsi| si.* = @max(1e-30, si.* + alpha * dsi);
        for (z_p, dz_p) |*zi, dzi| zi.* = @max(1e-30, zi.* + alpha * dzi);
        for (u_soc, du_soc) |*ui, dui| ui.* += alpha * dui;
        for (z_soc, dz_soc) |*zi, dzi| zi.* += alpha * dzi;

        for (x) |xi| if (!std.math.isFinite(xi) or @abs(xi) > 1e150) return error.NumericOverflow;
    }

    if (stats) |s| {
        s.iterations += iter;
        s.solve_ns +|= elapsed(options, start);
    }

    if (!guard.check()) {
        if (stats) |s| s.rejected_source += 1;
        return error.SourceMutated;
    }

    const m_rows = src_snap.constraints.items.len;
    const y_out = try g.alloc(f64, m_rows);
    var y_owned = true;
    errdefer if (y_owned) g.free(y_out);
    @memset(y_out, 0);

    if (final_cert) |*fc| {
        const v_start = stamp(options);
        const ok = fc.verify(m, options.conic_constraints, options.tolerance) catch |err| {
            if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
            if (!guard.check()) {
                if (stats) |s| s.rejected_source += 1;
                return error.SourceMutated;
            }
            return err;
        };
        if (stats) |s| s.verify_ns +|= elapsed(options, v_start);

        if (!guard.check()) {
            if (stats) |s| s.rejected_source += 1;
            return error.SourceMutated;
        }

        if (!ok) return error.UncertifiedSolution;
        @memcpy(x, fc.x);
        for (0..m_rows) |r| y_out[r] = fc.y_row_lower[r] - fc.y_row_upper[r];

        const obj = fc.primal_objective;
        const db = fc.certified_dual_bound;
        const sobj = fc.source_objective;
        const sdb = fc.source_dual_bound;
        const gap = fc.certified_duality_gap;
        const pr = fc.max_primal_violation;
        const dr = fc.max_dual_residual;
        const cert_moved = fc.*;
        final_cert = null;
        final_cert_owned = false;
        x_owned = false;
        y_owned = false;
        if (stats) |s| s.certified += 1;

        return .{
            .allocator = g,
            .status = .optimal,
            .x = x,
            .y = y_out,
            .objective = obj,
            .dual_bound = db,
            .source_objective = sobj,
            .source_dual_bound = sdb,
            .duality_gap = gap,
            .iterations = iter,
            .primal_residual = pr,
            .dual_residual = dr,
            .certificate = cert_moved,
        };
    }

    for (cp.eq_origins, y_eq) |orig, yv| {
        if (orig == .row_eq) y_out[orig.row_eq] += -yv;
    }
    for (cp.ineq_origins, z_p) |orig, zv| {
        switch (orig) {
            .row_lower => |r| y_out[r] += zv,
            .row_upper => |r| y_out[r] -= zv,
            else => {},
        }
    }
    var obj_est: f64 = cp.offset_min;
    for (0..n) |i| {
        obj_est += cp.c_min[i] * x[i];
        for (0..n) |j| obj_est += 0.5 * cp.p_dense[i * n + j] * x[i] * x[j];
    }
    const src_obj_est: f64 = if (src_snap.objective_sense == .minimize) obj_est else -obj_est;
    const default_src_db: f64 = if (src_snap.objective_sense == .minimize) -model.inf else model.inf;

    x_owned = false;
    y_owned = false;
    return .{
        .allocator = g,
        .status = status,
        .x = x,
        .y = y_out,
        .objective = obj_est,
        .dual_bound = -model.inf,
        .source_objective = src_obj_est,
        .source_dual_bound = default_src_db,
        .duality_gap = model.inf,
        .iterations = iter,
        .primal_residual = last_p_res,
        .dual_residual = last_d_res,
        .certificate = null,
    };
}

inline fn ds_p_aff_or_step(v: f64) f64 {
    return v;
}
