//! Pure-Zig Primal-Dual Predictor-Corrector (Mehrotra / Nesterov-Todd) Interior-Point
//! Barrier Solver for LP, Convex Sparse/Diagonal QP, and Second-Order Cone Programming
//! (SOCP & Rotated SOCP) with Sparse AMD/LDL^T KKT Solves, Certified Dual Bounds, and
//! Certified Homogeneous Self-Dual (HSD) Infeasibility / Unboundedness (`extremum.barrier`, v0.2.1).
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
const sparse_ldl = @import("sparse_ldl.zig");
const curvature = @import("curvature.zig");
const cert = @import("certificate.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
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

pub const KktSolver = enum {
    /// Automatically selects sparse AMD + symbolic-reuse LDL^T for sparse/medium/large systems.
    auto,
    /// Legacy dense augmented KKT factorization (for baseline comparisons / tiny dense systems).
    dense,
    /// Sparse fill-reducing AMD ordering + symbolic-reuse sparse regularized LDL^T.
    sparse_ldl,
};

pub const HsdMode = enum {
    /// Run primary Mehrotra/NT solver first; automatically invoke HSD on divergence or limits.
    auto,
    /// Solve directly with the Homogeneous Self-Dual (HSD) embedding from iteration 0.
    always,
    /// Disable HSD embedding (v0.2.0 behavior; infeasible/unbounded problems return limits).
    off,
};

pub const Options = struct {
    tolerance: f64 = 1e-8,
    max_iterations: usize = 100,
    /// Extra arbitrary-dimension SOC / Rotated SOC constraints beyond `Model.cones`.
    conic_constraints: []const ConicConstraint = &.{},
    /// Primal/dual KKT diagonal regularization floor for rank-deficient/free systems.
    regularization: f64 = 1e-11,
    /// KKT linear solver backend (`.auto` uses sparse AMD + LDL^T symbolic reuse).
    kkt_solver: KktSolver = .auto,
    /// Homogeneous Self-Dual (HSD) embedding mode for infeasibility/unboundedness certification.
    hsd: HsdMode = .auto,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Status = enum {
    optimal,
    infeasible,
    unbounded,
    iteration_limit,
    time_limit,
    numerical_limit,
};

pub const Stats = struct {
    calls: usize = 0,
    iterations: usize = 0,
    kkt_factorizations: usize = 0,
    sparse_symbolic_analyses: usize = 0,
    hsd_invocations: usize = 0,
    certified: usize = 0,
    certified_infeasible: usize = 0,
    certified_unbounded: usize = 0,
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
            if (sumToInterval(&sum)) |iv| return iv;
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

fn sumToInterval(s: *const cert.Sum) ?Interval {
    const rv = s.value() orelse return null;
    if (rv == 0.0 and s.zero()) return .{ .lo = 0, .hi = 0 };
    var diff = s.*;
    diff.add(-rv, 1);
    if (diff.zero()) return .{ .lo = rv, .hi = rv };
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

        var p_csc = buildQuadraticCsc(g, &c.source) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        defer p_csc.deinit();
        ensurePsdSparse(g, n, p_csc) catch |err| {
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

        const max_p_viol = (try computeMaxPrimalViolation(g, &c.source, c.extra_cones, c.x)) orelse return false;
        if (max_p_viol > tol or c.max_primal_violation < max_p_viol or c.max_primal_violation > tol) return false;

        if (!std.math.isFinite(c.source_objective) or !std.math.isFinite(c.source_dual_bound)) return false;
        const metrics = try computeCertifiedBounds(g, &c.source, p_csc, c.extra_cones, c.x, c.y_row_lower, c.y_row_upper, c.z_lower, c.z_upper, c.cone_duals);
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

/// Self-contained zero-tolerance Farkas primal infeasibility certificate for LP, QP, SOCP, and RSOCP.
/// Proves via exact sums and outward IEEE-754 interval arithmetic that for every primal-feasible `x`:
///   `0 <= r_ray^T x + beta_ray <= certified_separator < 0`
/// where all linear multipliers are nonnegative and every cone dual lies in `K_c*` with zero tolerance.
pub const InfeasibilityCertificate = struct {
    allocator: Allocator,
    source: model.Model,
    extra_cones: []OwnedCone,
    y_row_lower: []f64,
    y_row_upper: []f64,
    z_lower: []f64,
    z_upper: []f64,
    cone_duals: []ConeDual,
    /// Certified strict upper bound on `sup_{x in [l,u]} (r_ray^T x + beta_ray)`; always strictly `< 0`.
    certified_separator: f64,
    /// Outward upper bound on `||r_ray||_inf`.
    max_ray_residual: f64,
    /// True iff every cone dual also passes checked Rational membership (vacuous when no cones).
    exact_rational_certified: bool,

    pub fn deinit(c: *InfeasibilityCertificate) void {
        const g = c.allocator;
        c.source.deinit();
        for (c.extra_cones) |*ec| ec.deinit(g);
        g.free(c.extra_cones);
        g.free(c.y_row_lower);
        g.free(c.y_row_upper);
        g.free(c.z_lower);
        g.free(c.z_upper);
        for (c.cone_duals) |cd| g.free(cd.s);
        g.free(c.cone_duals);
        c.* = undefined;
    }

    pub fn matches(c: *const InfeasibilityCertificate, m: *const model.Model, extra: []const ConicConstraint) bool {
        if (!sameModelFull(&c.source, m)) return false;
        if (c.extra_cones.len != extra.len) return false;
        const n = m.variables.items.len;
        for (c.extra_cones, extra) |owned, ext| {
            if (!sameConeSpec(owned, ext, n)) return false;
        }
        return true;
    }

    pub fn verify(c: *const InfeasibilityCertificate, m: *const model.Model, extra: []const ConicConstraint) !bool {
        @setFloatMode(.strict);
        if (!c.matches(m, extra)) return false;
        if (!validCertificateSource(&c.source, c.extra_cones)) return false;

        const g = c.allocator;
        const n = c.source.variables.items.len;
        const m_rows = c.source.constraints.items.len;
        const n_model_cones = c.source.cones.items.len;
        const total_cones = n_model_cones + c.extra_cones.len;

        if (c.y_row_lower.len != m_rows or c.y_row_upper.len != m_rows or
            c.z_lower.len != n or c.z_upper.len != n or c.cone_duals.len != total_cones)
        {
            return false;
        }
        if (!allFinite(c.y_row_lower) or !allFinite(c.y_row_upper) or
            !allFinite(c.z_lower) or !allFinite(c.z_upper) or
            !std.math.isFinite(c.certified_separator) or !std.math.isFinite(c.max_ray_residual))
        {
            return false;
        }
        if (c.certified_separator >= 0.0 or c.max_ray_residual < 0.0) return false;

        var p_csc = buildQuadraticCsc(g, &c.source) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        defer p_csc.deinit();
        ensurePsdSparse(g, n, p_csc) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };

        const check = try evaluateInfeasibilityRay(
            g,
            &c.source,
            c.extra_cones,
            c.y_row_lower,
            c.y_row_upper,
            c.z_lower,
            c.z_upper,
            c.cone_duals,
        );
        if (!check.valid or check.sep_hi >= 0.0) return false;
        if (c.certified_separator < check.sep_hi or c.certified_separator >= 0.0) return false;
        if (c.max_ray_residual < check.max_ray_res_hi) return false;
        if (c.exact_rational_certified and !check.exact_rational_ok) return false;
        return true;
    }
};

/// Self-contained primal unboundedness / dual infeasibility certificate for LP, Convex QP, SOCP, and RSOCP.
/// Proves with ZERO tolerance that `d != 0` satisfies `Q >= 0`, `Q d = 0`, `d` is in the exact
/// recession cone of all box bounds, linear constraints, and cones (`A_c d in K_c`), and `c^T d < 0`.
/// When `witness_x` is present (always populated for `Status.unbounded`), also verifies primal
/// feasibility of `witness_x` within `tol`, proving `inf f(x) = -inf`.
pub const UnboundednessCertificate = struct {
    allocator: Allocator,
    source: model.Model,
    extra_cones: []OwnedCone,
    /// Nonzero recession direction `d`.
    d: []f64,
    /// Optional primal-feasible witness point `x_0` (always non-null when `Solution.status == .unbounded`).
    witness_x: ?[]f64,
    /// Certified strict upper bound on normalized `c^T d`; always strictly `< 0`.
    certified_slope: f64,
    /// Slope in `source.objective_sense` (`certified_slope` for `.minimize`, `-certified_slope` for `.maximize`).
    source_slope: f64,
    /// Outward primal violation of `witness_x` (`0` when `witness_x == null`).
    max_witness_violation: f64,
    /// True iff every cone recession check `A_c d in K_c` also passes checked Rational membership.
    exact_rational_certified: bool,

    pub fn deinit(c: *UnboundednessCertificate) void {
        const g = c.allocator;
        c.source.deinit();
        for (c.extra_cones) |*ec| ec.deinit(g);
        g.free(c.extra_cones);
        g.free(c.d);
        if (c.witness_x) |wx| g.free(wx);
        c.* = undefined;
    }

    pub fn matches(c: *const UnboundednessCertificate, m: *const model.Model, extra: []const ConicConstraint) bool {
        if (!sameModelFull(&c.source, m)) return false;
        if (c.extra_cones.len != extra.len) return false;
        const n = m.variables.items.len;
        for (c.extra_cones, extra) |owned, ext| {
            if (!sameConeSpec(owned, ext, n)) return false;
        }
        return true;
    }

    pub fn verify(c: *const UnboundednessCertificate, m: *const model.Model, extra: []const ConicConstraint, tol: f64) !bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(tol) or tol < 0.0) return false;
        if (!c.matches(m, extra)) return false;
        if (!validCertificateSource(&c.source, c.extra_cones)) return false;

        const g = c.allocator;
        const n = c.source.variables.items.len;
        if (c.d.len != n or !allFinite(c.d) or
            !std.math.isFinite(c.certified_slope) or !std.math.isFinite(c.source_slope) or
            !std.math.isFinite(c.max_witness_violation) or c.max_witness_violation < 0.0)
        {
            return false;
        }
        if (c.certified_slope >= 0.0) return false;

        var p_csc = buildQuadraticCsc(g, &c.source) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        defer p_csc.deinit();
        ensurePsdSparse(g, n, p_csc) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };

        const rec = try evaluateRecessionDirection(g, &c.source, p_csc, c.extra_cones, c.d);
        if (!rec.valid or rec.slope_hi >= 0.0) return false;
        if (c.certified_slope < rec.slope_hi or c.certified_slope >= 0.0) return false;
        if (c.exact_rational_certified and !rec.exact_rational_ok) return false;

        if (c.source.objective_sense == .minimize) {
            if (@as(u64, @bitCast(c.source_slope)) != @as(u64, @bitCast(c.certified_slope))) return false;
        } else {
            if (@as(u64, @bitCast(c.source_slope)) != @as(u64, @bitCast(-c.certified_slope))) return false;
        }

        if (c.witness_x) |wx| {
            if (wx.len != n or !allFinite(wx)) return false;
            const max_w_viol = (try computeMaxPrimalViolation(g, &c.source, c.extra_cones, wx)) orelse return false;
            if (max_w_viol > tol or c.max_witness_violation < max_w_viol or c.max_witness_violation > tol) return false;
        } else {
            if (c.max_witness_violation != 0.0) return false;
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
    infeasibility_certificate: ?InfeasibilityCertificate = null,
    unboundedness_certificate: ?UnboundednessCertificate = null,

    pub fn deinit(s: *Solution) void {
        s.allocator.free(s.x);
        s.allocator.free(s.y);
        if (s.certificate) |*cert_ptr| cert_ptr.deinit();
        if (s.infeasibility_certificate) |*ic_ptr| ic_ptr.deinit();
        if (s.unboundedness_certificate) |*uc_ptr| uc_ptr.deinit();
        s.* = undefined;
    }

    pub fn verify(s: *const Solution, m: *const model.Model, extra: []const ConicConstraint, tol: f64) !bool {
        @setFloatMode(.strict);
        switch (s.status) {
            .optimal => {
                if (s.infeasibility_certificate != null or s.unboundedness_certificate != null) return false;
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
            },
            .infeasible => {
                if (s.certificate != null or s.unboundedness_certificate != null) return false;
                const ic = if (s.infeasibility_certificate) |*p| p else return false;
                if (s.x.len != ic.source.variables.items.len or s.y.len != ic.y_row_lower.len or s.y.len != ic.y_row_upper.len) return false;
                for (s.y, ic.y_row_lower, ic.y_row_upper) |a, lo, hi| {
                    if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(lo - hi))) return false;
                }
                const expected_src: f64 = if (m.objective_sense == .minimize) model.inf else -model.inf;
                if (s.objective != model.inf or s.dual_bound != model.inf or
                    s.source_objective != expected_src or s.source_dual_bound != expected_src or
                    s.duality_gap != model.inf or s.dual_residual != ic.max_ray_residual) return false;
                return ic.verify(m, extra);
            },
            .unbounded => {
                if (s.certificate != null or s.infeasibility_certificate != null) return false;
                const uc = if (s.unboundedness_certificate) |*p| p else return false;
                const wx = uc.witness_x orelse return false;
                if (s.x.len != wx.len or s.y.len != uc.source.constraints.items.len) return false;
                for (s.x, wx) |a, b| if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(b))) return false;
                const expected_src: f64 = if (m.objective_sense == .minimize) -model.inf else model.inf;
                if (s.objective != -model.inf or s.dual_bound != -model.inf or
                    s.source_objective != expected_src or s.source_dual_bound != expected_src or
                    s.duality_gap != model.inf or s.primal_residual != uc.max_witness_violation) return false;
                return uc.verify(m, extra, tol);
            },
            .iteration_limit, .time_limit, .numerical_limit => return false,
        }
    }
};

fn stamp(o: Options) i128 {
    return if (o.clock) |c| c.now(c.context) else 0;
}

fn elapsed(o: Options, start: i128) u64 {
    return clock_guard.elapsedNs(stamp(o), start);
}

fn upstreamLatch(maybe_clock: ?Clock) ?*clock_guard.ObserverLatch {
    const c = maybe_clock orelse return null;
    if (c.now == ClockGuard.now) {
        const guard: *ClockGuard = @ptrCast(@alignCast(c.context));
        const inner = guard.clock orelse return null;
        return GuardedClock.upstream(inner);
    }
    return GuardedClock.upstream(c);
}

fn budgetExceeded(o: Options, start: i128) bool {
    const c = o.clock orelse return false;
    return GuardedClock.budgetExceededWithUpstream(c, o.max_time_ns, start, upstreamLatch(o.clock));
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
        if (GuardedClock.upstreamMutated(guard.clock)) guard.mutated = true;
        if (!guard.mutated and !guard.sourcesMatch()) guard.mutated = true;
        if (guard.mutated) {
            if (guard.clock) |c| {
                if (GuardedClock.upstream(c)) |parent| parent.rejectSource();
            }
        }
        return !guard.mutated;
    }

    fn now(context: *anyopaque) i128 {
        const guard: *@This() = @ptrCast(@alignCast(context));
        _ = guard.check();
        const t = if (guard.clock) |c| c.now(c.context) else 0;
        _ = guard.check();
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

fn binarySearchUsize(slice: []const usize, target: usize) ?usize {
    var lo: usize = 0;
    var hi: usize = slice.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = slice[mid];
        if (v == target) return mid;
        if (v < target) lo = mid + 1 else hi = mid;
    }
    return null;
}

fn cscDiagSlot(p_csc: sparse.CscMatrix, j: usize) ?usize {
    const col = p_csc.index[p_csc.ptr[j]..p_csc.ptr[j + 1]];
    const rel = binarySearchUsize(col, j) orelse return null;
    return p_csc.ptr[j] + rel;
}

fn cscDiag(p_csc: sparse.CscMatrix, j: usize) f64 {
    return if (cscDiagSlot(p_csc, j)) |slot| p_csc.value[slot] else 0.0;
}

/// Builds a sparse CSC matrix directly from `m.quadratic.items` in O(nnz log nnz),
/// avoiding O(n^2) dense allocation while preserving exact duplicate/invalid-term errors.
fn buildQuadraticCsc(g: Allocator, m: *const model.Model) !sparse.CscMatrix {
    const n = m.variables.items.len;
    if (n != 0 and n > std.math.maxInt(usize) / n) return error.DimensionOverflow;

    var nz: std.ArrayList(sparse.Entry) = .empty;
    defer nz.deinit(g);
    for (m.quadratic.items) |e| {
        if (e.row >= n or e.col >= n or !std.math.isFinite(e.value)) return error.InvalidTerm;
        if (e.value == 0.0) continue;
        try nz.append(g, e);
    }

    std.mem.sort(sparse.Entry, nz.items, {}, struct {
        fn less(_: void, a: sparse.Entry, b: sparse.Entry) bool {
            return a.col < b.col or (a.col == b.col and a.row < b.row);
        }
    }.less);

    if (nz.items.len > 1) {
        for (1..nz.items.len) |k| {
            if (nz.items[k].col == nz.items[k - 1].col and nz.items[k].row == nz.items[k - 1].row) {
                return error.DuplicateQuadraticEntry;
            }
        }
    }

    const ptr = try g.alloc(usize, n + 1);
    var ptr_owned = true;
    errdefer if (ptr_owned) g.free(ptr);
    @memset(ptr, 0);

    const index = try g.alloc(usize, nz.items.len);
    var idx_owned = true;
    errdefer if (idx_owned) g.free(index);

    const value = try g.alloc(f64, nz.items.len);

    for (nz.items, 0..) |e, k| {
        index[k] = e.row;
        value[k] = e.value;
        ptr[e.col + 1] += 1;
    }
    for (0..n) |j| ptr[j + 1] += ptr[j];

    ptr_owned = false;
    idx_owned = false;
    return .{
        .allocator = g,
        .rows = n,
        .cols = n,
        .ptr = ptr,
        .index = index,
        .value = value,
    };
}

/// Sparse exact PSD certification: identical outward-rounded Gershgorin diagonal dominance
/// proof to `curvature.ensurePsd` in O(nnz(Q) log d) without O(n^2) allocation, falling
/// back to exact dyadic Bareiss (`curvature.ensurePsd`) whenever not diagonally dominant.
fn ensurePsdSparse(g: Allocator, n: usize, p_csc: sparse.CscMatrix) !void {
    @setFloatMode(.strict);
    if (n != 0 and n > std.math.maxInt(usize) / n) return error.DimensionOverflow;
    if (p_csc.rows != n or p_csc.cols != n) return error.DimensionMismatch;
    for (p_csc.value) |v| if (!std.math.isFinite(v)) return error.InvalidMatrix;
    if (p_csc.value.len == 0) return;

    var dominant = true;
    for (0..n) |i| {
        const start = p_csc.ptr[i];
        const end = p_csc.ptr[i + 1];
        const diag = cscDiag(p_csc, i);
        if (diag < 0.0) return error.NonConvex;
        var upper: f64 = 0.0;
        for (start..end) |k| {
            const j = p_csc.index[k];
            if (j == i) continue;
            const val = p_csc.value[k];
            const twin_col = p_csc.index[p_csc.ptr[j]..p_csc.ptr[j + 1]];
            const twin_val: f64 = if (binarySearchUsize(twin_col, i)) |rel| p_csc.value[p_csc.ptr[j] + rel] else 0.0;
            if (val != twin_val) return error.NotSymmetric;
            if (diag == 0.0 and val != 0.0) return error.NonConvex;
            if (val != 0.0) upper = std.math.nextAfter(f64, upper + @abs(val), std.math.inf(f64));
        }
        if (diag < upper) dominant = false;
    }
    if (dominant) return;
    const p_dense = try p_csc.toDense(g);
    defer g.free(p_dense);
    try curvature.ensurePsd(g, n, p_dense);
}

fn computeMaxPrimalViolation(
    g: Allocator,
    m: *const model.Model,
    extra_cones: []const OwnedCone,
    x: []const f64,
) !?f64 {
    @setFloatMode(.strict);
    var max_p_viol: f64 = 0.0;
    for (m.variables.items, x) |v, xv| {
        if (v.lower > v.upper) return null;
        if (std.math.isFinite(v.lower)) {
            const viol = Interval.sub(Interval.point(v.lower), Interval.point(xv)).hi;
            if (viol > max_p_viol) max_p_viol = viol;
        }
        if (std.math.isFinite(v.upper)) {
            const viol = Interval.sub(Interval.point(xv), Interval.point(v.upper)).hi;
            if (viol > max_p_viol) max_p_viol = viol;
        }
    }
    for (m.constraints.items) |r| {
        if (r.lower > r.upper) return null;
        var act = cert.Sum{};
        for (r.terms) |t| act.add(t.coefficient, x[t.variable]);
        const iv = sumToInterval(&act) orelse return null;
        if (std.math.isFinite(r.lower)) {
            const viol = Interval.sub(Interval.point(r.lower), iv).hi;
            if (viol > max_p_viol) max_p_viol = viol;
        }
        if (std.math.isFinite(r.upper)) {
            const viol = Interval.sub(iv, Interval.point(r.upper)).hi;
            if (viol > max_p_viol) max_p_viol = viol;
        }
    }
    for (m.cones.items) |mc| {
        var normal_sum = cert.Sum{};
        normal_sum.add(mc.mu, x[mc.normal]);
        const normal_iv = sumToInterval(&normal_sum) orelse return null;
        const viol = conePrimalViolationOutward(.second_order, &.{ normal_iv, Interval.point(x[mc.tangent1]), Interval.point(x[mc.tangent2]) });
        if (viol > max_p_viol) max_p_viol = viol;
    }
    for (extra_cones) |ec| {
        const u_ivs = try g.alloc(Interval, ec.coords.len);
        defer g.free(u_ivs);
        for (ec.coords, 0..) |coord, k| {
            var s = cert.Sum{};
            s.add(coord.offset, 1);
            for (coord.terms) |t| s.add(t.coefficient, x[t.variable]);
            u_ivs[k] = sumToInterval(&s) orelse return null;
        }
        const viol = conePrimalViolationOutward(ec.kind, u_ivs);
        if (viol > max_p_viol) max_p_viol = viol;
    }
    if (!std.math.isFinite(max_p_viol)) return null;
    return max_p_viol;
}

/// Zero-tolerance verification that EVERY point in interval box `u` lies in cone `K`:
/// - `.second_order`: `u[0].lo >= 0` and `u[0].lo^2 - sum_{i>=1} max(|u[i].lo|, |u[i].hi|)^2 >= 0`
/// - `.rotated_second_order`: `u[0].lo >= 0, u[1].lo >= 0` and `2 u[0].lo u[1].lo - sum_{i>=2} max(|u[i].lo|, |u[i].hi|)^2 >= 0`
pub fn verifyConeIntervalExactOrOutward(kind: ConeKind, u: []const Interval) bool {
    @setFloatMode(.strict);
    for (u) |iv| if (!std.math.isFinite(iv.lo) or !std.math.isFinite(iv.hi) or iv.lo > iv.hi) return false;
    switch (kind) {
        .second_order => {
            if (u.len < 2 or u[0].lo < 0.0) return false;
            var all_exact = true;
            for (u) |iv| if (iv.lo != iv.hi) {
                all_exact = false;
                break;
            };
            if (all_exact) {
                var quad = cert.Sum{};
                quad.add(u[0].lo, u[0].lo);
                for (u[1..]) |iv| quad.add(-iv.lo, iv.lo);
                if (quad.valid) return quad.nonNegative();
            }
            var acc = Interval.mulScalar(u[0].lo, u[0].lo);
            for (u[1..]) |iv| {
                const m = @max(@abs(iv.lo), @abs(iv.hi));
                acc = Interval.sub(acc, Interval.mulScalar(m, m));
            }
            return acc.lo >= 0.0;
        },
        .rotated_second_order => {
            if (u.len < 3 or u[0].lo < 0.0 or u[1].lo < 0.0) return false;
            var all_exact = true;
            for (u) |iv| if (iv.lo != iv.hi) {
                all_exact = false;
                break;
            };
            if (all_exact) {
                var quad = cert.Sum{};
                quad.add(u[0].lo, u[1].lo);
                quad.add(u[0].lo, u[1].lo);
                for (u[2..]) |iv| quad.add(-iv.lo, iv.lo);
                if (quad.valid) return quad.nonNegative();
            }
            const p01 = Interval.mulScalar(u[0].lo, u[1].lo);
            var acc = Interval.add(p01, p01);
            for (u[2..]) |iv| {
                const m = @max(@abs(iv.lo), @abs(iv.hi));
                acc = Interval.sub(acc, Interval.mulScalar(m, m));
            }
            return acc.lo >= 0.0;
        },
    }
}

fn checkConeRationalIntervals(kind: ConeKind, u: []const Interval) bool {
    for (u) |iv| if (iv.lo != iv.hi) return false;
    switch (kind) {
        .second_order => {
            if (u.len < 2 or u[0].lo < 0.0) return false;
            const r0 = R.fromF64(u[0].lo) catch return false;
            var acc = r0.mul(r0) catch return false;
            for (u[1..]) |iv| {
                const ri = R.fromF64(iv.lo) catch return false;
                const sq = ri.mul(ri) catch return false;
                acc = acc.sub(sq) catch return false;
            }
            return acc.num >= 0;
        },
        .rotated_second_order => {
            if (u.len < 3 or u[0].lo < 0.0 or u[1].lo < 0.0) return false;
            const r0 = R.fromF64(u[0].lo) catch return false;
            const r1 = R.fromF64(u[1].lo) catch return false;
            const prod = r0.mul(r1) catch return false;
            var acc = prod.add(prod) catch return false;
            for (u[2..]) |iv| {
                const ri = R.fromF64(iv.lo) catch return false;
                const sq = ri.mul(ri) catch return false;
                acc = acc.sub(sq) catch return false;
            }
            return acc.num >= 0;
        },
    }
}

const InfeasibilityMetrics = struct {
    valid: bool = false,
    sep_hi: f64 = model.inf,
    max_ray_res_hi: f64 = model.inf,
    exact_rational_ok: bool = false,
};

fn evaluateInfeasibilityRay(
    g: Allocator,
    m: *const model.Model,
    extra_cones: []const OwnedCone,
    y_row_lower: []const f64,
    y_row_upper: []const f64,
    z_lower: []const f64,
    z_upper: []const f64,
    cone_duals: []const ConeDual,
) !InfeasibilityMetrics {
    @setFloatMode(.strict);
    const n = m.variables.items.len;
    const n_mc = m.cones.items.len;
    const total_cones = n_mc + extra_cones.len;

    if (y_row_lower.len != m.constraints.items.len or y_row_upper.len != m.constraints.items.len or
        z_lower.len != n or z_upper.len != n or cone_duals.len != total_cones)
    {
        return .{};
    }

    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        if (yl < 0.0 or yu < 0.0) return .{};
        if (yl != 0.0 and !std.math.isFinite(r.lower)) return .{};
        if (yu != 0.0 and !std.math.isFinite(r.upper)) return .{};
    }
    for (m.variables.items, z_lower, z_upper) |v, zl, zu| {
        if (zl < 0.0 or zu < 0.0) return .{};
        if (zl != 0.0 and !std.math.isFinite(v.lower)) return .{};
        if (zu != 0.0 and !std.math.isFinite(v.upper)) return .{};
    }

    var exact_rat = true;
    for (0..total_cones) |ci| {
        const cd = cone_duals[ci];
        if (!allFinite(cd.s)) return .{};
        const expected_kind: ConeKind = if (ci < n_mc) .second_order else extra_cones[ci - n_mc].kind;
        const expected_dim: usize = if (ci < n_mc) 3 else extra_cones[ci - n_mc].coords.len;
        if (cd.kind != expected_kind or cd.s.len != expected_dim) return .{};
        if (!verifyDualConeExactOrOutward(cd.kind, cd.s)) return .{};
        if (!checkDualConeRational(cd.kind, cd.s)) exact_rat = false;
    }

    var r_ray = try g.alloc(cert.Sum, n);
    defer g.free(r_ray);
    for (0..n) |j| {
        var s = cert.Sum{};
        s.add(1.0, z_lower[j]);
        s.add(-1.0, z_upper[j]);
        r_ray[j] = s;
    }
    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        for (r.terms) |t| {
            if (yl != 0.0) r_ray[t.variable].add(t.coefficient, yl);
            if (yu != 0.0) r_ray[t.variable].add(-t.coefficient, yu);
        }
    }
    for (m.cones.items, 0..) |mc, ci| {
        const s = cone_duals[ci].s;
        r_ray[mc.normal].add(mc.mu, s[0]);
        r_ray[mc.tangent1].add(1.0, s[1]);
        r_ray[mc.tangent2].add(1.0, s[2]);
    }
    for (extra_cones, 0..) |ec, idx| {
        const s = cone_duals[n_mc + idx].s;
        for (ec.coords, 0..) |coord, k| {
            if (s[k] == 0.0) continue;
            for (coord.terms) |t| r_ray[t.variable].add(t.coefficient, s[k]);
        }
    }

    var beta_sum = cert.Sum{};
    for (m.constraints.items, y_row_lower, y_row_upper) |r, yl, yu| {
        if (yl != 0.0) beta_sum.add(-yl, r.lower);
        if (yu != 0.0) beta_sum.add(yu, r.upper);
    }
    for (m.variables.items, z_lower, z_upper) |v, zl, zu| {
        if (zl != 0.0) beta_sum.add(-zl, v.lower);
        if (zu != 0.0) beta_sum.add(zu, v.upper);
    }
    for (extra_cones, 0..) |ec, idx| {
        const s = cone_duals[n_mc + idx].s;
        for (ec.coords, 0..) |coord, k| {
            if (coord.offset != 0.0 and s[k] != 0.0) beta_sum.add(coord.offset, s[k]);
        }
    }

    var sep_iv = sumToInterval(&beta_sum) orelse return .{};
    var max_res_hi: f64 = 0.0;
    for (0..n) |j| {
        const r_iv = sumToInterval(&r_ray[j]) orelse return .{};
        const abs_hi = @max(@abs(r_iv.lo), @abs(r_iv.hi));
        if (abs_hi > max_res_hi) max_res_hi = abs_hi;
        if (r_iv.lo == 0.0 and r_iv.hi == 0.0) continue;

        const vj = m.variables.items[j];
        var term_hi: f64 = -model.inf;
        for ([2]f64{ r_iv.lo, r_iv.hi }) |rv| {
            if (rv == 0.0) {
                term_hi = @max(term_hi, 0.0);
            } else if (rv > 0.0) {
                if (!std.math.isFinite(vj.upper)) return .{};
                term_hi = @max(term_hi, Interval.mulScalar(rv, vj.upper).hi);
            } else {
                if (!std.math.isFinite(vj.lower)) return .{};
                term_hi = @max(term_hi, Interval.mulScalar(rv, vj.lower).hi);
            }
        }
        sep_iv = Interval.add(sep_iv, .{ .lo = term_hi, .hi = term_hi });
    }

    if (!std.math.isFinite(sep_iv.hi) or sep_iv.hi >= 0.0) return .{};
    return .{
        .valid = true,
        .sep_hi = sep_iv.hi,
        .max_ray_res_hi = max_res_hi,
        .exact_rational_ok = exact_rat,
    };
}

const RecessionMetrics = struct {
    valid: bool = false,
    slope_hi: f64 = model.inf,
    exact_rational_ok: bool = false,
};

fn evaluateRecessionDirection(
    g: Allocator,
    m: *const model.Model,
    p_csc: sparse.CscMatrix,
    extra_cones: []const OwnedCone,
    d: []const f64,
) !RecessionMetrics {
    @setFloatMode(.strict);
    const n = m.variables.items.len;
    if (d.len != n or !allFinite(d)) return .{};

    var nonzero = false;
    for (d) |dj| if (dj != 0.0) {
        nonzero = true;
        break;
    };
    if (!nonzero) return .{};

    // 1. Exact Q d = 0 (since Q is symmetric, row i of Q is col i of p_csc).
    for (0..n) |i| {
        var qs = cert.Sum{};
        for (p_csc.ptr[i]..p_csc.ptr[i + 1]) |k| qs.add(p_csc.value[k], d[p_csc.index[k]]);
        if (!qs.zero()) return .{};
    }

    // 2. Exact box recession cone.
    for (m.variables.items, d) |v, dj| {
        if (std.math.isFinite(v.lower) and dj < 0.0) return .{};
        if (std.math.isFinite(v.upper) and dj > 0.0) return .{};
    }

    // 3. Exact linear row recession cone.
    for (m.constraints.items) |r| {
        var act = cert.Sum{};
        for (r.terms) |t| act.add(t.coefficient, d[t.variable]);
        if (!act.valid) return .{};
        if (std.math.isFinite(r.lower) and !act.nonNegative()) return .{};
        if (std.math.isFinite(r.upper) and !act.nonPositive()) return .{};
    }

    // 4. Zero-tolerance conic recession cone (A_c d in K_c; no affine offset).
    var exact_rat = true;
    for (m.cones.items) |mc| {
        var head_sum = cert.Sum{};
        head_sum.add(mc.mu, d[mc.normal]);
        const head_iv = sumToInterval(&head_sum) orelse return .{};
        const u_ivs = [_]Interval{ head_iv, Interval.point(d[mc.tangent1]), Interval.point(d[mc.tangent2]) };
        if (!verifyConeIntervalExactOrOutward(.second_order, &u_ivs)) return .{};
        if (!checkConeRationalIntervals(.second_order, &u_ivs)) exact_rat = false;
    }
    for (extra_cones) |ec| {
        const u_ivs = try g.alloc(Interval, ec.coords.len);
        defer g.free(u_ivs);
        for (ec.coords, 0..) |coord, k| {
            var s = cert.Sum{};
            for (coord.terms) |t| s.add(t.coefficient, d[t.variable]);
            u_ivs[k] = sumToInterval(&s) orelse return .{};
        }
        if (!verifyConeIntervalExactOrOutward(ec.kind, u_ivs)) return .{};
        if (!checkConeRationalIntervals(ec.kind, u_ivs)) exact_rat = false;
    }

    // 5. Strict improving slope c^T d < 0.
    var cd_sum = cert.Sum{};
    for (m.variables.items, d) |v, dj| cd_sum.add(v.cost, dj);
    const cd_iv = sumToInterval(&cd_sum) orelse return .{};
    if (!std.math.isFinite(cd_iv.hi) or cd_iv.hi >= 0.0) return .{};

    return .{
        .valid = true,
        .slope_hi = cd_iv.hi,
        .exact_rational_ok = exact_rat,
    };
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
    p_csc: sparse.CscMatrix,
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
        for (p_csc.ptr[i]..p_csc.ptr[i + 1]) |k| {
            row_sum.add(p_csc.value[k], x[p_csc.index[k]]);
        }
        qx_iv[i] = sumToInterval(&row_sum) orelse return .{};
        if (x[i] != 0) {
            xqx_iv = Interval.add(xqx_iv, Interval.scalePos(qx_iv[i], x[i]));
        }
    }
    const half_xqx_iv = Interval.scalePos(xqx_iv, 0.5);

    var lin_p = cert.Sum{};
    lin_p.add(sign, m.objective_offset);
    for (m.variables.items, x) |v, xv| lin_p.add(sign * v.cost, xv);
    const lin_p_iv = sumToInterval(&lin_p) orelse return .{};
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

    const dual_const_iv = sumToInterval(&dual_const_sum) orelse return .{};

    const lin_rd_iv = try g.alloc(Interval, n);
    defer g.free(lin_rd_iv);

    // Check whether any variable with infinite lower/upper bound has a nonzero dual residual:
    var need_free_qp = false;
    var max_dual_res_hi: f64 = 0;
    for (0..n) |j| {
        const lin_iv = sumToInterval(&lin_rd_sums[j]) orelse return .{};
        lin_rd_iv[j] = lin_iv;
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
            const lin_iv = lin_rd_iv[j];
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
        const diag_slots = try g.alloc(usize, n);
        defer g.free(diag_slots);
        @memset(free_mask, false);
        @memset(eps_vec, 0);
        @memset(diag_slots, sparse_ldl.none);

        for (0..n) |j| {
            const vj = m.variables.items[j];
            const lin_iv = lin_rd_iv[j];
            const rd_iv = Interval.add(qx_iv[j], lin_iv);
            if ((rd_iv.hi > 0 and !std.math.isFinite(vj.lower)) or
                (rd_iv.lo < 0 and !std.math.isFinite(vj.upper)))
            {
                free_mask[j] = true;
                const dslot = cscDiagSlot(p_csc, j) orelse return .{};
                const pjj = p_csc.value[dslot];
                if (pjj <= 0) return .{};
                diag_slots[j] = dslot;
                eps_vec[j] = @min(1e-4, pjj * 0.0625);
            }
        }

        const p_red_val = try g.dupe(f64, p_csc.value);
        defer g.free(p_red_val);
        const p_red_csc = sparse.CscMatrix{
            .allocator = g,
            .rows = n,
            .cols = n,
            .ptr = p_csc.ptr,
            .index = p_csc.index,
            .value = p_red_val,
        };

        // Try six progressively smaller diagonal subtractions. The represented
        // Q_red, not an idealized subtraction, is the matrix passed to ensurePsdSparse.
        var psd_ok = false;
        var scale: f64 = 1.0;
        for (0..6) |_| {
            @memcpy(p_red_val, p_csc.value);
            for (0..n) |j| {
                if (free_mask[j]) p_red_val[diag_slots[j]] -= scale * eps_vec[j];
            }
            if (ensurePsdSparse(g, n, p_red_csc)) |_| {
                for (0..n) |j| {
                    if (!free_mask[j]) continue;
                    // The actual removed curvature MUST be the EXACT difference
                    // Q[j,j] - Q_red[j,j], not the rounded subtraction request.
                    var delta = cert.Sum{};
                    delta.add(p_csc.value[diag_slots[j]], 1);
                    delta.add(-p_red_val[diag_slots[j]], 1);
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
            for (p_red_csc.ptr[i]..p_red_csc.ptr[i + 1]) |k| {
                rs.add(p_red_csc.value[k], x[p_red_csc.index[k]]);
            }
            qredx_iv[i] = sumToInterval(&rs) orelse return .{};
            if (x[i] != 0) xqredx_iv = Interval.add(xqredx_iv, Interval.scalePos(qredx_iv[i], x[i]));
        }
        dual_iv = Interval.sub(dual_const_iv, Interval.scalePos(xqredx_iv, 0.5));

        for (0..n) |j| {
            const lin_iv = lin_rd_iv[j];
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

        var p_csc = try buildQuadraticCsc(g, m);
        var p_csc_owned = true;
        errdefer if (p_csc_owned) p_csc.deinit();
        try ensurePsdSparse(g, n, p_csc);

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

    /// Legacy dense augmented KKT factorization (`(n + m_eq + m_soc) x (n + m_eq + m_soc)`).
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

        for (0..n) |j| {
            for (cp.p_csc.ptr[j]..cp.p_csc.ptr[j + 1]) |k| {
                mat[cp.p_csc.index[k] * dim + j] = cp.p_csc.value[k];
            }
            mat[j * dim + j] += reg_p;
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

/// Symbolic-reuse sparse augmented KKT solver backed by `sparse_ldl` (quotient-graph AMD +
/// exact CSC symbolic etree/pattern computed ONCE per solve; zero-allocation numeric updates).
/// Single-term box/row inequalities are eliminated directly into the primal diagonal (0 fill),
/// while multi-term inequality rows are kept augmented as `-(s_r / z_r + reg_d)` to prevent
/// dense-row clique fill and improve conditioning.
const SparseKktContext = struct {
    g: Allocator,
    dim: usize,
    n: usize,
    m_eq: usize,
    m_ineq_aug: usize,
    m_soc: usize,
    ineq_aug_pos: []usize,
    aug_to_ineq: []usize,
    elim_var: []usize,
    elim_coeff: []f64,
    elim_coeff_sq: []f64,
    elim_var_slot: []usize,
    diag_slots: []usize,
    soc_block_slots: []usize,
    base_ap_val: []f64,
    sign_pattern: []i8,
    sym: sparse_ldl.Symbolic,
    num: sparse_ldl.Numeric,
    kkt_rhs: []f64,
    kkt_sol: []f64,

    fn init(g: Allocator, cp: *const CompiledProblem) !SparseKktContext {
        const n = cp.n;
        const m_eq = cp.m_eq;
        const m_soc = cp.m_soc;
        const g_st = cp.g_ineq_csr.storage;

        const ineq_aug_pos = try g.alloc(usize, cp.m_ineq);
        var aug_pos_owned = true;
        errdefer if (aug_pos_owned) g.free(ineq_aug_pos);
        @memset(ineq_aug_pos, sparse_ldl.none);

        const elim_var = try g.alloc(usize, cp.m_ineq);
        var elim_var_owned = true;
        errdefer if (elim_var_owned) g.free(elim_var);
        @memset(elim_var, sparse_ldl.none);

        const elim_coeff = try g.alloc(f64, cp.m_ineq);
        var elim_coeff_owned = true;
        errdefer if (elim_coeff_owned) g.free(elim_coeff);
        @memset(elim_coeff, 0.0);

        const elim_coeff_sq = try g.alloc(f64, cp.m_ineq);
        var elim_sq_owned = true;
        errdefer if (elim_sq_owned) g.free(elim_coeff_sq);
        @memset(elim_coeff_sq, 0.0);

        var m_ineq_aug: usize = 0;
        for (0..cp.m_ineq) |r| {
            const start = g_st.ptr[r];
            const end = g_st.ptr[r + 1];
            const len = end - start;
            if (len == 1) {
                elim_var[r] = g_st.index[start];
                elim_coeff[r] = g_st.value[start];
                elim_coeff_sq[r] = g_st.value[start] * g_st.value[start];
            } else if (len >= 2) {
                ineq_aug_pos[r] = m_ineq_aug;
                m_ineq_aug += 1;
            }
        }

        const aug_to_ineq = try g.alloc(usize, m_ineq_aug);
        var aug_to_owned = true;
        errdefer if (aug_to_owned) g.free(aug_to_ineq);
        for (0..cp.m_ineq) |r| {
            if (ineq_aug_pos[r] != sparse_ldl.none) aug_to_ineq[ineq_aug_pos[r]] = r;
        }

        const aug_base = n + m_eq;
        const soc_base = aug_base + m_ineq_aug;
        const dim = soc_base + m_soc;
        if (dim == std.math.maxInt(usize)) return error.DimensionOverflow;

        const upper_ptr = try g.alloc(usize, dim + 1);
        defer g.free(upper_ptr);
        var upper_idx: std.ArrayList(usize) = .empty;
        defer upper_idx.deinit(g);
        var upper_base_vals: std.ArrayList(f64) = .empty;
        defer upper_base_vals.deinit(g);

        upper_ptr[0] = 0;

        for (0..n) |j| {
            var saw_diag = false;
            for (cp.p_csc.ptr[j]..cp.p_csc.ptr[j + 1]) |k| {
                const i = cp.p_csc.index[k];
                if (i <= j) {
                    try upper_idx.append(g, i);
                    try upper_base_vals.append(g, cp.p_csc.value[k]);
                    if (i == j) saw_diag = true;
                }
            }
            if (!saw_diag) {
                try upper_idx.append(g, j);
                try upper_base_vals.append(g, 0.0);
            }
            upper_ptr[j + 1] = upper_idx.items.len;
        }

        const eq_st = cp.a_eq_csr.storage;
        for (0..m_eq) |r| {
            const c = n + r;
            for (eq_st.ptr[r]..eq_st.ptr[r + 1]) |k| {
                try upper_idx.append(g, eq_st.index[k]);
                try upper_base_vals.append(g, eq_st.value[k]);
            }
            try upper_idx.append(g, c);
            try upper_base_vals.append(g, 0.0);
            upper_ptr[c + 1] = upper_idx.items.len;
        }

        for (aug_to_ineq, 0..) |r, a| {
            const c = aug_base + a;
            for (g_st.ptr[r]..g_st.ptr[r + 1]) |k| {
                try upper_idx.append(g, g_st.index[k]);
                try upper_base_vals.append(g, g_st.value[k]);
            }
            try upper_idx.append(g, c);
            try upper_base_vals.append(g, 0.0);
            upper_ptr[c + 1] = upper_idx.items.len;
        }

        const f_st = cp.f_soc_csr.storage;
        var total_soc_upper: usize = 0;
        for (cp.soc_blocks) |blk| {
            total_soc_upper += (blk.dim * (blk.dim + 1)) / 2;
            for (0..blk.dim) |local_j| {
                const r = blk.offset + local_j;
                const c = soc_base + r;
                for (f_st.ptr[r]..f_st.ptr[r + 1]) |k| {
                    try upper_idx.append(g, f_st.index[k]);
                    try upper_base_vals.append(g, -f_st.value[k]);
                }
                for (0..local_j + 1) |local_i| {
                    try upper_idx.append(g, soc_base + blk.offset + local_i);
                    try upper_base_vals.append(g, 0.0);
                }
                upper_ptr[c + 1] = upper_idx.items.len;
            }
        }

        var sym = try sparse_ldl.Symbolic.analyzeUpper(g, dim, upper_ptr, upper_idx.items, .amd);
        var sym_owned = true;
        errdefer if (sym_owned) sym.deinit();

        var num = try sparse_ldl.Numeric.init(g, &sym);
        var num_owned = true;
        errdefer if (num_owned) num.deinit();

        const base_ap_val = try g.alloc(f64, sym.nnz_a_upper);
        var base_owned = true;
        errdefer if (base_owned) g.free(base_ap_val);
        @memset(base_ap_val, 0.0);
        for (upper_base_vals.items, sym.map) |v, slot| {
            if (slot != sparse_ldl.none) base_ap_val[slot] = v;
        }

        const diag_slots = try g.alloc(usize, dim);
        var diag_owned = true;
        errdefer if (diag_owned) g.free(diag_slots);
        for (0..dim) |k| {
            diag_slots[k] = sym.findSlot(k, k) orelse return error.InvalidMatrix;
        }

        const elim_var_slot = try g.alloc(usize, cp.m_ineq);
        var elim_slot_owned = true;
        errdefer if (elim_slot_owned) g.free(elim_var_slot);
        for (0..cp.m_ineq) |r| {
            elim_var_slot[r] = if (elim_var[r] != sparse_ldl.none) diag_slots[elim_var[r]] else sparse_ldl.none;
        }

        const soc_block_slots = try g.alloc(usize, total_soc_upper);
        var soc_slots_owned = true;
        errdefer if (soc_slots_owned) g.free(soc_block_slots);
        var cursor: usize = 0;
        for (cp.soc_blocks) |blk| {
            for (0..blk.dim) |local_j| {
                const cj = soc_base + blk.offset + local_j;
                for (0..local_j + 1) |local_i| {
                    const ri = soc_base + blk.offset + local_i;
                    soc_block_slots[cursor] = sym.findSlot(ri, cj) orelse return error.InvalidMatrix;
                    cursor += 1;
                }
            }
        }

        const sign_pattern = try g.alloc(i8, dim);
        var sign_owned = true;
        errdefer if (sign_owned) g.free(sign_pattern);
        for (0..n) |i| sign_pattern[i] = 1;
        for (n..dim) |i| sign_pattern[i] = -1;

        const kkt_rhs = try g.alloc(f64, dim);
        var rhs_owned = true;
        errdefer if (rhs_owned) g.free(kkt_rhs);

        const kkt_sol = try g.alloc(f64, dim);

        aug_pos_owned = false;
        elim_var_owned = false;
        elim_coeff_owned = false;
        elim_sq_owned = false;
        aug_to_owned = false;
        sym_owned = false;
        num_owned = false;
        base_owned = false;
        diag_owned = false;
        elim_slot_owned = false;
        soc_slots_owned = false;
        sign_owned = false;
        rhs_owned = false;

        return .{
            .g = g,
            .dim = dim,
            .n = n,
            .m_eq = m_eq,
            .m_ineq_aug = m_ineq_aug,
            .m_soc = m_soc,
            .ineq_aug_pos = ineq_aug_pos,
            .aug_to_ineq = aug_to_ineq,
            .elim_var = elim_var,
            .elim_coeff = elim_coeff,
            .elim_coeff_sq = elim_coeff_sq,
            .elim_var_slot = elim_var_slot,
            .diag_slots = diag_slots,
            .soc_block_slots = soc_block_slots,
            .base_ap_val = base_ap_val,
            .sign_pattern = sign_pattern,
            .sym = sym,
            .num = num,
            .kkt_rhs = kkt_rhs,
            .kkt_sol = kkt_sol,
        };
    }

    fn deinit(ctx: *SparseKktContext) void {
        const g = ctx.g;
        ctx.num.deinit();
        ctx.sym.deinit();
        g.free(ctx.ineq_aug_pos);
        g.free(ctx.aug_to_ineq);
        g.free(ctx.elim_var);
        g.free(ctx.elim_coeff);
        g.free(ctx.elim_coeff_sq);
        g.free(ctx.elim_var_slot);
        g.free(ctx.diag_slots);
        g.free(ctx.soc_block_slots);
        g.free(ctx.base_ap_val);
        g.free(ctx.sign_pattern);
        g.free(ctx.kkt_rhs);
        g.free(ctx.kkt_sol);
        ctx.* = undefined;
    }

    fn factorNumeric(
        ctx: *SparseKktContext,
        cp: *const CompiledProblem,
        s_p: []const f64,
        z_p: []const f64,
        d_ineq: []const f64,
        nt_blocks: []const NtBlock,
        reg_p: f64,
        reg_d: f64,
        dyn_delta: f64,
    ) !void {
        const ap = ctx.num.ap_val;
        @memcpy(ap, ctx.base_ap_val);

        for (0..cp.n) |j| ap[ctx.diag_slots[j]] += reg_p;
        for (0..cp.m_ineq) |r| {
            const slot = ctx.elim_var_slot[r];
            if (slot != sparse_ldl.none) {
                ap[slot] += d_ineq[r] * ctx.elim_coeff_sq[r];
            }
        }
        for (0..cp.m_eq) |r| {
            ap[ctx.diag_slots[cp.n + r]] = -reg_d;
        }
        const aug_base = cp.n + cp.m_eq;
        for (ctx.aug_to_ineq, 0..) |r, a| {
            const inv_d = @min(1e18, @max(1e-18, s_p[r] / z_p[r]));
            ap[ctx.diag_slots[aug_base + a]] = -(inv_d + reg_d);
        }

        var cursor: usize = 0;
        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const t2 = nt.theta * nt.theta;
            for (0..blk.dim) |j| {
                for (0..j + 1) |i| {
                    var hij = 2.0 * t2 * nt.w_bar[i] * nt.w_bar[j];
                    if (i == j) {
                        hij += if (i == 0) -t2 else t2;
                        hij += reg_d;
                    }
                    ap[ctx.soc_block_slots[cursor]] = -hij;
                    cursor += 1;
                }
            }
        }

        _ = try ctx.num.factor(&ctx.sym, .{
            .static_reg_eps = 0.0,
            .dynamic_reg_eps = 1e-14,
            .dynamic_reg_delta = dyn_delta,
            .sign_pattern = ctx.sign_pattern,
        });
    }

    fn solveStep(
        ctx: *SparseKktContext,
        cp: *const CompiledProblem,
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
        soc_tmp1: []f64,
    ) !void {
        const n = cp.n;
        const m_eq = cp.m_eq;
        const m_soc = cp.m_soc;
        const aug_base = n + m_eq;
        const soc_base = aug_base + ctx.m_ineq_aug;

        @memcpy(ctx.kkt_rhs[0..n], rhs_dual);
        @memcpy(ctx.kkt_rhs[n .. n + m_eq], rhs_eq);

        for (0..cp.m_ineq) |r| {
            const aug_pos = ctx.ineq_aug_pos[r];
            if (aug_pos == sparse_ldl.none) {
                const vj = ctx.elim_var[r];
                if (vj != sparse_ldl.none) {
                    const dz_tmp = (rhs_comp_p[r] - z_p[r] * rhs_ineq[r]) / s_p[r];
                    ctx.kkt_rhs[vj] -= ctx.elim_coeff[r] * dz_tmp;
                }
            } else {
                const inv_d = @min(1e18, @max(1e-18, s_p[r] / z_p[r]));
                ctx.kkt_rhs[aug_base + aug_pos] = rhs_ineq[r] - inv_d * (rhs_comp_p[r] / s_p[r]);
            }
        }

        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt.applyW(rhs_comp_soc[sl..el], soc_tmp1[sl..el]);
            for (sl..el) |k| ctx.kkt_rhs[soc_base + k] = rhs_soc[k] - soc_tmp1[k];
        }

        try ctx.num.solveRefined(&ctx.sym, ctx.kkt_rhs, ctx.kkt_sol, 2);
        @memcpy(dx, ctx.kkt_sol[0..n]);
        @memcpy(dy, ctx.kkt_sol[n .. n + m_eq]);
        @memcpy(dz_soc, ctx.kkt_sol[soc_base .. soc_base + m_soc]);

        try cp.g_ineq_csr.spmv(dx, ds_p);
        for (0..cp.m_ineq) |r| {
            ds_p[r] = rhs_ineq[r] - ds_p[r];
            const aug_pos = ctx.ineq_aug_pos[r];
            if (aug_pos == sparse_ldl.none) {
                dz_p[r] = (rhs_comp_p[r] - z_p[r] * ds_p[r]) / s_p[r];
            } else {
                dz_p[r] = ctx.kkt_sol[aug_base + aug_pos];
            }
        }

        try cp.f_soc_csr.spmv(dx, du_soc);
        for (0..m_soc) |k| du_soc[k] += rhs_soc[k];
    }
};

const DenseKktWorkspace = struct {
    g: Allocator,
    dim: usize,
    kkt_rhs: []f64,
    kkt_sol: []f64,
    kkt_w1: []f64,
    kkt_w2: []f64,
    factor: ?KktFactor = null,

    fn init(g: Allocator, cp: *const CompiledProblem) !DenseKktWorkspace {
        const dim = cp.n + cp.m_eq + cp.m_soc;
        const kkt_rhs = try g.alloc(f64, dim);
        var rhs_owned = true;
        errdefer if (rhs_owned) g.free(kkt_rhs);
        const kkt_sol = try g.alloc(f64, dim);
        var sol_owned = true;
        errdefer if (sol_owned) g.free(kkt_sol);
        const kkt_w1 = try g.alloc(f64, dim);
        var w1_owned = true;
        errdefer if (w1_owned) g.free(kkt_w1);
        const kkt_w2 = try g.alloc(f64, dim);

        rhs_owned = false;
        sol_owned = false;
        w1_owned = false;
        return .{
            .g = g,
            .dim = dim,
            .kkt_rhs = kkt_rhs,
            .kkt_sol = kkt_sol,
            .kkt_w1 = kkt_w1,
            .kkt_w2 = kkt_w2,
        };
    }

    fn deinit(dn: *DenseKktWorkspace) void {
        if (dn.factor) |*kf| kf.deinit();
        dn.g.free(dn.kkt_rhs);
        dn.g.free(dn.kkt_sol);
        dn.g.free(dn.kkt_w1);
        dn.g.free(dn.kkt_w2);
        dn.* = undefined;
    }

    fn factorDense(
        dn: *DenseKktWorkspace,
        cp: *const CompiledProblem,
        d_ineq: []const f64,
        nt_blocks: []const NtBlock,
        reg_p: f64,
        reg_d: f64,
    ) !void {
        const fresh = try KktFactor.assemble(dn.g, cp, d_ineq, nt_blocks, reg_p, reg_d);
        if (dn.factor) |*old| old.deinit();
        dn.factor = fresh;
    }

    fn solveStep(
        dn: *DenseKktWorkspace,
        cp: *const CompiledProblem,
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
        soc_tmp1: []f64,
    ) !void {
        const kf = &(dn.factor orelse return error.InvalidMatrix);
        const n = cp.n;
        const m_eq = cp.m_eq;
        const m_soc = cp.m_soc;
        const soc_base = n + m_eq;

        @memcpy(dn.kkt_rhs[0..n], rhs_dual);
        @memcpy(dn.kkt_rhs[n .. n + m_eq], rhs_eq);

        for (0..cp.m_ineq) |i| {
            dz_p[i] = (rhs_comp_p[i] - z_p[i] * rhs_ineq[i]) / s_p[i];
        }
        csrMulAddTranspose(cp.g_ineq_csr, dz_p, -1.0, dn.kkt_rhs[0..n]);

        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt.applyW(rhs_comp_soc[sl..el], soc_tmp1[sl..el]);
            for (sl..el) |k| dn.kkt_rhs[soc_base + k] = rhs_soc[k] - soc_tmp1[k];
        }

        try kf.solveRefined(dn.kkt_rhs, dn.kkt_sol, dn.kkt_w1, dn.kkt_w2);
        @memcpy(dx, dn.kkt_sol[0..n]);
        @memcpy(dy, dn.kkt_sol[n .. n + m_eq]);
        @memcpy(dz_soc, dn.kkt_sol[soc_base .. soc_base + m_soc]);

        try cp.g_ineq_csr.spmv(dx, ds_p);
        for (0..cp.m_ineq) |i| {
            ds_p[i] = rhs_ineq[i] - ds_p[i];
            dz_p[i] = (rhs_comp_p[i] - z_p[i] * ds_p[i]) / s_p[i];
        }

        try cp.f_soc_csr.spmv(dx, du_soc);
        for (0..m_soc) |k| du_soc[k] += rhs_soc[k];
    }
};

const KktEngine = union(enum) {
    sparse: SparseKktContext,
    dense: DenseKktWorkspace,

    fn init(g: Allocator, cp: *const CompiledProblem, solver: KktSolver, stats: ?*Stats) !KktEngine {
        const use_sparse: bool = switch (solver) {
            .sparse_ldl, .auto => true,
            .dense => false,
        };
        if (use_sparse) {
            if (stats) |s| s.sparse_symbolic_analyses += 1;
            return .{ .sparse = try SparseKktContext.init(g, cp) };
        }
        return .{ .dense = try DenseKktWorkspace.init(g, cp) };
    }

    fn deinit(eng: *KktEngine) void {
        switch (eng.*) {
            .sparse => |*sp| sp.deinit(),
            .dense => |*dn| dn.deinit(),
        }
        eng.* = undefined;
    }

    fn factor(
        eng: *KktEngine,
        cp: *const CompiledProblem,
        s_p: []const f64,
        z_p: []const f64,
        d_ineq: []const f64,
        nt_blocks: []const NtBlock,
        base_reg: f64,
        stats: ?*Stats,
    ) !bool {
        var reg_scale: f64 = 1.0;
        while (reg_scale <= 1e8) : (reg_scale *= 100.0) {
            if (stats) |s| s.kkt_factorizations += 1;
            const reg = base_reg * reg_scale;
            switch (eng.*) {
                .sparse => |*sp| {
                    const dyn_delta: f64 = if (reg_scale == 1.0) 0.0 else @max(1e-7, reg);
                    sp.factorNumeric(cp, s_p, z_p, d_ineq, nt_blocks, reg, reg, dyn_delta) catch |err| {
                        if (err == error.OutOfMemory) return error.OutOfMemory;
                        continue;
                    };
                    return true;
                },
                .dense => |*dn| {
                    dn.factorDense(cp, d_ineq, nt_blocks, reg, reg) catch |err| {
                        if (err == error.OutOfMemory) return error.OutOfMemory;
                        continue;
                    };
                    return true;
                },
            }
        }
        return false;
    }

    fn solveStep(
        eng: *KktEngine,
        cp: *const CompiledProblem,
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
        soc_tmp1: []f64,
    ) !void {
        switch (eng.*) {
            .sparse => |*sp| try sp.solveStep(cp, s_p, z_p, nt_blocks, rhs_dual, rhs_eq, rhs_ineq, rhs_soc, rhs_comp_p, rhs_comp_soc, dx, dy, ds_p, dz_p, du_soc, dz_soc, soc_tmp1),
            .dense => |*dn| try dn.solveStep(cp, s_p, z_p, nt_blocks, rhs_dual, rhs_eq, rhs_ineq, rhs_soc, rhs_comp_p, rhs_comp_soc, dx, dy, ds_p, dz_p, du_soc, dz_soc, soc_tmp1),
        }
    }
};

fn cloneExtraSnap(g: Allocator, extra_snap: []const OwnedCone) ![]OwnedCone {
    const extra_copy = try g.alloc(OwnedCone, extra_snap.len);
    var extra_init: usize = 0;
    var extra_copy_owned = true;
    errdefer if (extra_copy_owned) {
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
    extra_copy_owned = false;
    return extra_copy;
}

fn buildTmpExtraCones(
    g: Allocator,
    extra_snap: []const OwnedCone,
    tmp_extra: *[]ConicConstraint,
    tmp_coords: *[][]AffineExpr,
) !void {
    const te = try g.alloc(ConicConstraint, extra_snap.len);
    var te_owned = true;
    errdefer if (te_owned) g.free(te);

    const tc = try g.alloc([]AffineExpr, extra_snap.len);
    var tc_init: usize = 0;
    var tc_owned = true;
    errdefer if (tc_owned) {
        for (tc[0..tc_init]) |sl| g.free(sl);
        g.free(tc);
    };
    for (extra_snap, 0..) |ec, idx| {
        const ae = try g.alloc(AffineExpr, ec.coords.len);
        tc[idx] = ae;
        tc_init += 1;
        for (ec.coords, 0..) |co, k| ae[k] = .{ .terms = co.terms, .offset = co.offset };
        te[idx] = .{ .kind = ec.kind, .coords = ae };
    }
    te_owned = false;
    tc_owned = false;
    tmp_extra.* = te;
    tmp_coords.* = tc;
}

fn freeTmpExtraCones(g: Allocator, tmp_extra: []ConicConstraint, tmp_coords: [][]AffineExpr) void {
    for (tmp_coords) |sl| g.free(sl);
    g.free(tmp_coords);
    g.free(tmp_extra);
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

    const extra_copy = try cloneExtraSnap(g, extra_snap);
    var extra_copy_owned = true;
    defer if (extra_copy_owned) {
        for (extra_copy) |*ec| ec.deinit(g);
        g.free(extra_copy);
    };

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
        defer if (s_vec_owned) g.free(s_vec);
        const kind: ConeKind = switch (blk.origin) {
            .model_cone, .extra_soc => .second_order,
            .extra_rsoc => .rotated_second_order,
        };
        switch (blk.origin) {
            .model_cone, .extra_soc => @memcpy(s_vec, z_slice),
            .extra_rsoc => {
                s_vec[0] = inv_sqrt2 * (z_slice[0] + z_slice[1]);
                s_vec[1] = inv_sqrt2 * (z_slice[0] - z_slice[1]);
                for (2..blk.dim) |k| s_vec[k] = z_slice[k];
            },
        }
        projectDualConeExact(kind, s_vec);
        if (!verifyDualConeExactOrOutward(kind, s_vec)) return null;
        const dst_idx: usize = switch (blk.origin) {
            .model_cone => |ci| ci,
            .extra_soc => |ei| n_mc + ei,
            .extra_rsoc => |ei| n_mc + ei,
        };
        cone_duals[dst_idx] = .{ .kind = kind, .s = s_vec };
        s_vec_owned = false;
        cd_init += 1;
    }

    const max_p_viol = (try computeMaxPrimalViolation(g, &src_copy, extra_copy, x)) orelse return null;
    if (max_p_viol > tol) return null;

    const metrics = try computeCertifiedBounds(g, &src_copy, cp.p_csc, extra_copy, x, y_row_lower, y_row_upper, z_lower, z_upper, cone_duals);
    if (!metrics.valid) return null;

    var p_obj: f64 = 0.5 * (metrics.primal_min_iv.lo + metrics.primal_min_iv.hi);
    if (p_obj < metrics.primal_min_iv.lo) p_obj = metrics.primal_min_iv.lo;
    if (p_obj > metrics.primal_min_iv.hi) p_obj = metrics.primal_min_iv.hi;
    const d_bound: f64 = metrics.dual_min_lo;
    const gap_hi: f64 = @max(0.0, Interval.sub(metrics.primal_min_iv, .{ .lo = d_bound, .hi = d_bound }).hi);
    const src_obj: f64 = if (src_copy.objective_sense == .minimize) p_obj else -p_obj;
    const src_db: f64 = if (src_copy.objective_sense == .minimize) d_bound else -d_bound;

    if (!std.math.isFinite(p_obj) or !std.math.isFinite(d_bound) or !std.math.isFinite(gap_hi) or
        !std.math.isFinite(src_obj) or !std.math.isFinite(src_db) or gap_hi > tol) return null;

    src_copy_owned = false;
    extra_copy_owned = false;
    x_owned = false;
    yrl_owned = false;
    yru_owned = false;
    zl_owned = false;
    zu_owned = false;
    cd_owned = false;

    return BarrierCertificate{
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
}

// ---------------------------------------------------------------------------
// Exact Rational Nullspace Polisher & Certified Farkas / Recession Builders
// ---------------------------------------------------------------------------

/// Given a small system `M w = 0` (`rows x cols`, `rows <= 48`, `cols <= 64`) and approximate
/// nonzero vector `w_approx`, computes an EXACT binary64 vector `w_out` (with cleared denominators)
/// satisfying `M w_out == 0` identically in `cert.Sum`. Propagates only `OutOfMemory`.
fn polishNullspaceExact(
    g: Allocator,
    rows: usize,
    cols: usize,
    m_flat: []const f64,
    w_approx: []const f64,
    w_out: []f64,
) error{OutOfMemory}!bool {
    if (rows == 0 or cols == 0 or rows > 48 or cols > 64) return false;

    const mat = try g.alloc(R, rows * cols);
    defer g.free(mat);
    for (m_flat, mat) |v, *dst| {
        dst.* = R.fromF64(v) catch return false;
    }

    const pivot_col = try g.alloc(usize, rows);
    defer g.free(pivot_col);
    const is_pivot_col = try g.alloc(bool, cols);
    defer g.free(is_pivot_col);
    @memset(is_pivot_col, false);

    const col_order = try g.alloc(usize, cols);
    defer g.free(col_order);
    for (0..cols) |c| col_order[c] = c;
    std.mem.sort(usize, col_order, w_approx, struct {
        fn less(wa: []const f64, a: usize, b: usize) bool {
            const aa = @abs(wa[a]);
            const ab = @abs(wa[b]);
            return aa < ab or (aa == ab and a < b);
        }
    }.less);

    var rank: usize = 0;
    for (col_order) |col| {
        if (rank >= rows) break;
        var piv: ?usize = null;
        for (rank..rows) |r| {
            if (!mat[r * cols + col].isZero()) {
                piv = r;
                break;
            }
        }
        const pr = piv orelse continue;
        if (pr != rank) {
            for (0..cols) |c| std.mem.swap(R, &mat[rank * cols + c], &mat[pr * cols + c]);
        }
        const pv = mat[rank * cols + col];
        for (0..cols) |c| {
            mat[rank * cols + c] = mat[rank * cols + c].div(pv) catch return false;
        }
        for (0..rows) |r| {
            if (r == rank) continue;
            const factor = mat[r * cols + col];
            if (factor.isZero()) continue;
            for (0..cols) |c| {
                const prod = factor.mul(mat[rank * cols + c]) catch return false;
                mat[r * cols + c] = mat[r * cols + c].sub(prod) catch return false;
            }
        }
        pivot_col[rank] = col;
        is_pivot_col[col] = true;
        rank += 1;
    }

    const n_free = cols - rank;
    if (n_free == 0) return false;

    const w_rat = try g.alloc(R, cols);
    defer g.free(w_rat);
    const ints = try g.alloc(i128, cols);
    defer g.free(ints);

    var max_free: f64 = 0.0;
    for (0..cols) |c| {
        if (!is_pivot_col[c]) max_free = @max(max_free, @abs(w_approx[c]));
    }
    if (max_free == 0.0 or !std.math.isFinite(max_free)) max_free = 1.0;

    const scales = if (n_free == 1) &[_]i64{1} else &[_]i64{ 16, 1024, 65536, 1048576 };
    scale_loop: for (scales) |sc| {
        const sc_f: f64 = @floatFromInt(sc);
        var any_free_nz = false;
        for (0..cols) |c| {
            if (is_pivot_col[c]) {
                w_rat[c] = R.zero;
            } else if (n_free == 1) {
                w_rat[c] = R.init(if (w_approx[c] >= 0.0) 1 else -1, 1) catch continue :scale_loop;
                any_free_nz = true;
            } else {
                const q_num: i64 = @intFromFloat(@round((w_approx[c] / max_free) * sc_f));
                if (q_num != 0) any_free_nz = true;
                w_rat[c] = R.init(q_num, sc) catch continue :scale_loop;
            }
        }
        if (!any_free_nz) continue :scale_loop;

        for (0..rank) |r| {
            var acc = R.zero;
            for (0..cols) |c| {
                if (!is_pivot_col[c] and !mat[r * cols + c].isZero() and !w_rat[c].isZero()) {
                    const prod = mat[r * cols + c].mul(w_rat[c]) catch continue :scale_loop;
                    acc = acc.sub(prod) catch continue :scale_loop;
                }
            }
            w_rat[pivot_col[r]] = acc;
        }

        var lcm_den: u128 = 1;
        for (w_rat) |q| {
            const d: u128 = @intCast(q.den);
            const g_val = std.math.gcd(lcm_den, d);
            const prod = @mulWithOverflow(lcm_den / g_val, d);
            if (prod[1] != 0 or prod[0] > @as(u128, @intCast(std.math.maxInt(i128)))) continue :scale_loop;
            lcm_den = prod[0];
        }
        const lcm_i: i128 = @intCast(lcm_den);
        var gcd_num: u128 = 0;
        for (w_rat, ints) |q, *out_i| {
            const mul_fac = @divExact(lcm_i, q.den);
            const p = @mulWithOverflow(q.num, mul_fac);
            if (p[1] != 0 or p[0] == std.math.minInt(i128)) continue :scale_loop;
            out_i.* = p[0];
            const abs_v: u128 = @intCast(if (p[0] < 0) -p[0] else p[0]);
            gcd_num = if (gcd_num == 0) abs_v else std.math.gcd(gcd_num, abs_v);
        }
        if (gcd_num == 0) continue :scale_loop;
        const gcd_i: i128 = @intCast(gcd_num);
        var dot_sign: f64 = 0.0;
        for (ints, 0..) |*iv, c| {
            iv.* = @divExact(iv.*, gcd_i);
            const rq = R.init(iv.*, 1) catch continue :scale_loop;
            const fv = rq.toF64Exact() catch continue :scale_loop;
            w_out[c] = fv;
            dot_sign += fv * w_approx[c];
        }
        if (dot_sign < 0.0) {
            for (w_out) |*v| v.* = -v.*;
        }

        var exact_zero = true;
        for (0..rows) |r| {
            var s = cert.Sum{};
            for (0..cols) |c| s.add(m_flat[r * cols + c], w_out[c]);
            if (!s.zero()) {
                exact_zero = false;
                break;
            }
        }
        if (exact_zero) return true;
    }
    return false;
}

const MultSlot = union(enum) {
    row_eq: usize,
    row_lower: usize,
    row_upper: usize,
    var_lower: usize,
    var_upper: usize,
    cone: struct { ci: usize, k: usize },
};

fn tryPolishFarkasFreeVars(
    g: Allocator,
    m: *const model.Model,
    extra: []const OwnedCone,
    y_rl: []f64,
    y_ru: []f64,
    z_l: []f64,
    z_u: []f64,
    cone_duals: []ConeDual,
) error{OutOfMemory}!bool {
    const n = m.variables.items.len;
    const n_mc = m.cones.items.len;

    var free_vars: std.ArrayList(usize) = .empty;
    defer free_vars.deinit(g);
    const var_to_row = try g.alloc(usize, n);
    defer g.free(var_to_row);
    @memset(var_to_row, sparse_ldl.none);

    for (m.variables.items, 0..) |v, j| {
        if (!std.math.isFinite(v.lower) or !std.math.isFinite(v.upper)) {
            var_to_row[j] = free_vars.items.len;
            try free_vars.append(g, j);
        }
    }
    if (free_vars.items.len == 0 or free_vars.items.len > 48) return false;

    var slots: std.ArrayList(MultSlot) = .empty;
    defer slots.deinit(g);
    var w_approx: std.ArrayList(f64) = .empty;
    defer w_approx.deinit(g);

    for (m.constraints.items, 0..) |r, ri| {
        var touches = false;
        for (r.terms) |t| if (var_to_row[t.variable] != sparse_ldl.none) {
            touches = true;
            break;
        };
        if (!touches) continue;
        if (r.lower == r.upper) {
            const net = y_rl[ri] - y_ru[ri];
            if (net != 0.0) {
                try slots.append(g, .{ .row_eq = ri });
                try w_approx.append(g, net);
            }
        } else {
            if (y_rl[ri] > 0.0) {
                try slots.append(g, .{ .row_lower = ri });
                try w_approx.append(g, y_rl[ri]);
            }
            if (y_ru[ri] > 0.0) {
                try slots.append(g, .{ .row_upper = ri });
                try w_approx.append(g, y_ru[ri]);
            }
        }
    }
    for (0..n) |j| {
        if (var_to_row[j] == sparse_ldl.none) continue;
        if (z_l[j] > 0.0) {
            try slots.append(g, .{ .var_lower = j });
            try w_approx.append(g, z_l[j]);
        }
        if (z_u[j] > 0.0) {
            try slots.append(g, .{ .var_upper = j });
            try w_approx.append(g, z_u[j]);
        }
    }
    for (m.cones.items, 0..) |mc, ci| {
        const s = cone_duals[ci].s;
        if (s[0] != 0.0 and var_to_row[mc.normal] != sparse_ldl.none) {
            try slots.append(g, .{ .cone = .{ .ci = ci, .k = 0 } });
            try w_approx.append(g, s[0]);
        }
        if (s[1] != 0.0 and var_to_row[mc.tangent1] != sparse_ldl.none) {
            try slots.append(g, .{ .cone = .{ .ci = ci, .k = 1 } });
            try w_approx.append(g, s[1]);
        }
        if (s[2] != 0.0 and var_to_row[mc.tangent2] != sparse_ldl.none) {
            try slots.append(g, .{ .cone = .{ .ci = ci, .k = 2 } });
            try w_approx.append(g, s[2]);
        }
    }
    for (extra, 0..) |ec, idx| {
        const ci = n_mc + idx;
        const s = cone_duals[ci].s;
        for (ec.coords, 0..) |coord, k| {
            if (s[k] == 0.0) continue;
            var touches = false;
            for (coord.terms) |t| if (var_to_row[t.variable] != sparse_ldl.none) {
                touches = true;
                break;
            };
            if (touches) {
                try slots.append(g, .{ .cone = .{ .ci = ci, .k = k } });
                try w_approx.append(g, s[k]);
            }
        }
    }

    const cols = slots.items.len;
    if (cols == 0 or cols > 64) return false;

    const full_rows = free_vars.items.len;
    const m_full = try g.alloc(f64, full_rows * cols);
    defer g.free(m_full);
    @memset(m_full, 0.0);

    for (slots.items, 0..) |slot, col| {
        switch (slot) {
            .row_eq => |ri| {
                for (m.constraints.items[ri].terms) |t| {
                    const fr = var_to_row[t.variable];
                    if (fr != sparse_ldl.none) m_full[fr * cols + col] += t.coefficient;
                }
            },
            .row_lower => |ri| {
                for (m.constraints.items[ri].terms) |t| {
                    const fr = var_to_row[t.variable];
                    if (fr != sparse_ldl.none) m_full[fr * cols + col] += t.coefficient;
                }
            },
            .row_upper => |ri| {
                for (m.constraints.items[ri].terms) |t| {
                    const fr = var_to_row[t.variable];
                    if (fr != sparse_ldl.none) m_full[fr * cols + col] -= t.coefficient;
                }
            },
            .var_lower => |j| m_full[var_to_row[j] * cols + col] += 1.0,
            .var_upper => |j| m_full[var_to_row[j] * cols + col] -= 1.0,
            .cone => |cs| {
                if (cs.ci < n_mc) {
                    const mc = m.cones.items[cs.ci];
                    if (cs.k == 0) m_full[var_to_row[mc.normal] * cols + col] += mc.mu;
                    if (cs.k == 1) m_full[var_to_row[mc.tangent1] * cols + col] += 1.0;
                    if (cs.k == 2) m_full[var_to_row[mc.tangent2] * cols + col] += 1.0;
                } else {
                    const coord = extra[cs.ci - n_mc].coords[cs.k];
                    for (coord.terms) |t| {
                        const fr = var_to_row[t.variable];
                        if (fr != sparse_ldl.none) m_full[fr * cols + col] += t.coefficient;
                    }
                }
            },
        }
    }

    var active_rows: usize = 0;
    for (0..full_rows) |r| {
        var nz = false;
        for (0..cols) |c| if (m_full[r * cols + c] != 0.0) {
            nz = true;
            break;
        };
        if (nz) {
            if (active_rows != r) {
                @memcpy(m_full[active_rows * cols .. (active_rows + 1) * cols], m_full[r * cols .. (r + 1) * cols]);
            }
            active_rows += 1;
        }
    }
    if (active_rows == 0) return true;

    const w_out = try g.alloc(f64, cols);
    defer g.free(w_out);
    if (!(try polishNullspaceExact(g, active_rows, cols, m_full[0 .. active_rows * cols], w_approx.items, w_out))) {
        return false;
    }

    var num_ratio: f64 = 0.0;
    var den_ratio: f64 = 0.0;
    for (w_out, w_approx.items) |wo, wa| {
        num_ratio += wo * wa;
        den_ratio += wa * wa;
    }
    const scale_ratio: f64 = if (den_ratio > 0.0 and num_ratio > 0.0) num_ratio / den_ratio else 1.0;
    for (y_rl) |*v| v.* *= scale_ratio;
    for (y_ru) |*v| v.* *= scale_ratio;
    for (z_l) |*v| v.* *= scale_ratio;
    for (z_u) |*v| v.* *= scale_ratio;
    for (cone_duals) |cd| {
        for (cd.s) |*sv| sv.* *= scale_ratio;
    }

    for (slots.items, w_out) |slot, val| {
        switch (slot) {
            .row_eq => |ri| {
                if (val >= 0.0) {
                    y_rl[ri] = val;
                    y_ru[ri] = 0.0;
                } else {
                    y_rl[ri] = 0.0;
                    y_ru[ri] = -val;
                }
            },
            .row_lower => |ri| {
                if (val < 0.0) return false;
                y_rl[ri] = val;
            },
            .row_upper => |ri| {
                if (val < 0.0) return false;
                y_ru[ri] = val;
            },
            .var_lower => |j| {
                if (val < 0.0) return false;
                z_l[j] = val;
            },
            .var_upper => |j| {
                if (val < 0.0) return false;
                z_u[j] = val;
            },
            .cone => |cs| {
                cone_duals[cs.ci].s[cs.k] = val;
            },
        }
    }
    return true;
}

fn absorbBoundedRayResiduals(
    m: *const model.Model,
    extra: []const OwnedCone,
    y_rl: []const f64,
    y_ru: []const f64,
    z_l: []f64,
    z_u: []f64,
    cone_duals: []const ConeDual,
) void {
    const n = m.variables.items.len;
    const n_mc = m.cones.items.len;
    for (0..n) |j| {
        const vj = m.variables.items[j];
        if (!std.math.isFinite(vj.lower) and !std.math.isFinite(vj.upper)) continue;
        var s = cert.Sum{};
        s.add(1.0, z_l[j]);
        s.add(-1.0, z_u[j]);
        for (m.constraints.items, y_rl, y_ru) |r, yl, yu| {
            if (yl == 0.0 and yu == 0.0) continue;
            for (r.terms) |t| if (t.variable == j) {
                if (yl != 0.0) s.add(t.coefficient, yl);
                if (yu != 0.0) s.add(-t.coefficient, yu);
            };
        }
        for (m.cones.items, 0..) |mc, ci| {
            const cs = cone_duals[ci].s;
            if (mc.normal == j) s.add(mc.mu, cs[0]);
            if (mc.tangent1 == j) s.add(1.0, cs[1]);
            if (mc.tangent2 == j) s.add(1.0, cs[2]);
        }
        for (extra, 0..) |ec, idx| {
            const cs = cone_duals[n_mc + idx].s;
            for (ec.coords, 0..) |coord, k| {
                if (cs[k] == 0.0) continue;
                for (coord.terms) |t| if (t.variable == j) s.add(t.coefficient, cs[k]);
            }
        }
        const rv = s.value() orelse continue;
        if (rv > 0.0 and std.math.isFinite(vj.upper)) {
            z_u[j] += rv;
        } else if (rv < 0.0 and std.math.isFinite(vj.lower)) {
            z_l[j] += -rv;
        }
    }
}

fn tryBuildInfeasibilityCertificate(
    g: Allocator,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    cp: *const CompiledProblem,
    y_eq: []const f64,
    z_p: []const f64,
    z_soc: []const f64,
) !?InfeasibilityCertificate {
    @setFloatMode(.strict);
    const n = cp.n;
    const m_rows = src_snap.constraints.items.len;
    const n_mc = src_snap.cones.items.len;
    const total_cones = n_mc + extra_snap.len;

    if (!allFinite(y_eq) or !allFinite(z_p) or !allFinite(z_soc)) return null;

    const raw_y_rl = try g.alloc(f64, m_rows);
    defer g.free(raw_y_rl);
    const raw_y_ru = try g.alloc(f64, m_rows);
    defer g.free(raw_y_ru);
    const raw_z_l = try g.alloc(f64, n);
    defer g.free(raw_z_l);
    const raw_z_u = try g.alloc(f64, n);
    defer g.free(raw_z_u);
    @memset(raw_y_rl, 0.0);
    @memset(raw_y_ru, 0.0);
    @memset(raw_z_l, 0.0);
    @memset(raw_z_u, 0.0);

    for (cp.eq_origins, y_eq) |orig, yv| {
        const lag_y = -yv;
        switch (orig) {
            .var_fixed => |j| {
                if (lag_y >= 0.0) raw_z_l[j] += lag_y else raw_z_u[j] += -lag_y;
            },
            .row_eq => |r| {
                if (lag_y >= 0.0) raw_y_rl[r] += lag_y else raw_y_ru[r] += -lag_y;
            },
        }
    }
    for (cp.ineq_origins, z_p) |orig, zv| {
        const pos_z = @max(0.0, zv);
        switch (orig) {
            .var_lower => |j| raw_z_l[j] += pos_z,
            .var_upper => |j| raw_z_u[j] += pos_z,
            .row_lower => |r| raw_y_rl[r] += pos_z,
            .row_upper => |r| raw_y_ru[r] += pos_z,
        }
    }

    const raw_cones = try g.alloc(ConeDual, total_cones);
    var rc_init: usize = 0;
    defer {
        for (raw_cones[0..rc_init]) |cd| g.free(cd.s);
        g.free(raw_cones);
    }
    const inv_sqrt2: f64 = 1.0 / @sqrt(2.0);
    for (cp.soc_blocks) |blk| {
        const z_slice = z_soc[blk.offset .. blk.offset + blk.dim];
        const s_vec = try g.alloc(f64, blk.dim);
        errdefer g.free(s_vec);
        const kind: ConeKind = switch (blk.origin) {
            .model_cone, .extra_soc => .second_order,
            .extra_rsoc => .rotated_second_order,
        };
        switch (blk.origin) {
            .model_cone, .extra_soc => @memcpy(s_vec, z_slice),
            .extra_rsoc => {
                s_vec[0] = inv_sqrt2 * (z_slice[0] + z_slice[1]);
                s_vec[1] = inv_sqrt2 * (z_slice[0] - z_slice[1]);
                for (2..blk.dim) |k| s_vec[k] = z_slice[k];
            },
        }
        const dst_idx: usize = switch (blk.origin) {
            .model_cone => |ci| ci,
            .extra_soc => |ei| n_mc + ei,
            .extra_rsoc => |ei| n_mc + ei,
        };
        raw_cones[dst_idx] = .{ .kind = kind, .s = s_vec };
        rc_init += 1;
    }

    var max_abs: f64 = 0.0;
    for (raw_y_rl) |v| max_abs = @max(max_abs, @abs(v));
    for (raw_y_ru) |v| max_abs = @max(max_abs, @abs(v));
    for (raw_z_l) |v| max_abs = @max(max_abs, @abs(v));
    for (raw_z_u) |v| max_abs = @max(max_abs, @abs(v));
    for (raw_cones) |cd| for (cd.s) |v| {
        max_abs = @max(max_abs, @abs(v));
    };
    if (max_abs <= 0.0 or !std.math.isFinite(max_abs)) return null;

    const inv_max = 1.0 / max_abs;
    for (raw_y_rl) |*v| v.* = if (@abs(v.* * inv_max) < 1e-12) 0.0 else v.* * inv_max;
    for (raw_y_ru) |*v| v.* = if (@abs(v.* * inv_max) < 1e-12) 0.0 else v.* * inv_max;
    for (raw_z_l) |*v| v.* = if (@abs(v.* * inv_max) < 1e-12) 0.0 else v.* * inv_max;
    for (raw_z_u) |*v| v.* = if (@abs(v.* * inv_max) < 1e-12) 0.0 else v.* * inv_max;
    for (raw_cones) |cd| {
        for (cd.s) |*v| v.* = if (@abs(v.* * inv_max) < 1e-12) 0.0 else v.* * inv_max;
        projectDualConeExact(cd.kind, cd.s);
    }

    const y_rl = try g.alloc(f64, m_rows);
    var yrl_owned = true;
    defer if (yrl_owned) g.free(y_rl);
    const y_ru = try g.alloc(f64, m_rows);
    var yru_owned = true;
    defer if (yru_owned) g.free(y_ru);
    const z_l = try g.alloc(f64, n);
    var zl_owned = true;
    defer if (zl_owned) g.free(z_l);
    const z_u = try g.alloc(f64, n);
    var zu_owned = true;
    defer if (zu_owned) g.free(z_u);

    const cone_duals = try g.alloc(ConeDual, total_cones);
    var cd_init: usize = 0;
    var cd_owned = true;
    defer if (cd_owned) {
        for (cone_duals[0..cd_init]) |cd| g.free(cd.s);
        g.free(cone_duals);
    };
    for (raw_cones, 0..) |rc, ci| {
        cone_duals[ci] = .{ .kind = rc.kind, .s = try g.alloc(f64, rc.s.len) };
        cd_init += 1;
    }

    const shrinks: []const f64 = if (total_cones > 0)
        &.{ 1.0, 1.0 - 1e-9, 1.0 - 1e-6, 1.0 - 1e-3 }
    else
        &.{1.0};

    var certified_metrics = InfeasibilityMetrics{};
    var found = false;

    attempt_loop: for (0..2) |pass| {
        for (shrinks) |shrink| {
            if (pass == 0 and shrink != 1.0) continue;
            @memcpy(y_rl, raw_y_rl);
            @memcpy(y_ru, raw_y_ru);
            @memcpy(z_l, raw_z_l);
            @memcpy(z_u, raw_z_u);
            for (raw_cones, cone_duals) |rc, cd| {
                @memcpy(cd.s, rc.s);
                if (shrink < 1.0) {
                    const tail_start: usize = if (cd.kind == .second_order) 1 else 2;
                    for (tail_start..cd.s.len) |k| cd.s[k] *= shrink;
                    projectDualConeExact(cd.kind, cd.s);
                }
            }
            if (pass == 1) {
                _ = try tryPolishFarkasFreeVars(g, src_snap, extra_snap, y_rl, y_ru, z_l, z_u, cone_duals);
            }
            absorbBoundedRayResiduals(src_snap, extra_snap, y_rl, y_ru, z_l, z_u, cone_duals);

            const check = try evaluateInfeasibilityRay(g, src_snap, extra_snap, y_rl, y_ru, z_l, z_u, cone_duals);
            if (check.valid and check.sep_hi < 0.0) {
                certified_metrics = check;
                found = true;
                break :attempt_loop;
            }
        }
    }
    if (!found) return null;

    var src_copy = try src_snap.clone(g);
    var src_copy_owned = true;
    defer if (src_copy_owned) src_copy.deinit();

    const extra_copy = try cloneExtraSnap(g, extra_snap);
    var extra_copy_owned = true;
    defer if (extra_copy_owned) {
        for (extra_copy) |*ec| ec.deinit(g);
        g.free(extra_copy);
    };

    src_copy_owned = false;
    extra_copy_owned = false;
    yrl_owned = false;
    yru_owned = false;
    zl_owned = false;
    zu_owned = false;
    cd_owned = false;

    var ic = InfeasibilityCertificate{
        .allocator = g,
        .source = src_copy,
        .extra_cones = extra_copy,
        .y_row_lower = y_rl,
        .y_row_upper = y_ru,
        .z_lower = z_l,
        .z_upper = z_u,
        .cone_duals = cone_duals,
        .certified_separator = certified_metrics.sep_hi,
        .max_ray_residual = certified_metrics.max_ray_res_hi,
        .exact_rational_certified = certified_metrics.exact_rational_ok,
    };
    var ic_owned = true;
    defer if (ic_owned) ic.deinit();

    var tmp_extra: []ConicConstraint = undefined;
    var tmp_coords: [][]AffineExpr = undefined;
    try buildTmpExtraCones(g, extra_snap, &tmp_extra, &tmp_coords);
    defer freeTmpExtraCones(g, tmp_extra, tmp_coords);

    if (!(try ic.verify(&ic.source, tmp_extra))) return null;
    ic_owned = false;
    return ic;
}

fn tryBuildRecessionDirection(
    g: Allocator,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    cp: *const CompiledProblem,
    x_in: []const f64,
) error{OutOfMemory}!?[]f64 {
    @setFloatMode(.strict);
    const n = cp.n;
    if (n == 0 or !allFinite(x_in)) return null;

    var max_abs: f64 = 0.0;
    for (x_in) |v| max_abs = @max(max_abs, @abs(v));
    if (max_abs <= 0.0 or !std.math.isFinite(max_abs)) return null;

    const d = try g.alloc(f64, n);
    var d_owned = true;
    defer if (d_owned) g.free(d);

    const inv_max = 1.0 / max_abs;
    for (src_snap.variables.items, x_in, d) |v, xv, *dj| {
        var val = xv * inv_max;
        if (@abs(val) < 1e-12) val = 0.0;
        if (v.lower == v.upper) {
            val = 0.0;
        } else {
            if (std.math.isFinite(v.lower) and val < 0.0) val = 0.0;
            if (std.math.isFinite(v.upper) and val > 0.0) val = 0.0;
        }
        dj.* = val;
    }

    const direct = try evaluateRecessionDirection(g, src_snap, cp.p_csc, extra_snap, d);
    if (direct.valid) {
        d_owned = false;
        return d;
    }

    var active_vars: std.ArrayList(usize) = .empty;
    defer active_vars.deinit(g);
    const var_to_col = try g.alloc(usize, n);
    defer g.free(var_to_col);
    @memset(var_to_col, sparse_ldl.none);

    for (0..n) |j| {
        if (d[j] != 0.0) {
            var_to_col[j] = active_vars.items.len;
            try active_vars.append(g, j);
        }
    }
    const cols = active_vars.items.len;
    if (cols > 0 and cols <= 64) {
        const d_active = try g.alloc(f64, cols);
        defer g.free(d_active);
        const d_exact = try g.alloc(f64, cols);
        defer g.free(d_exact);
        for (active_vars.items, 0..) |j, c| d_active[c] = d[j];

        const d_saved = try g.dupe(f64, d);
        defer g.free(d_saved);

        for (0..2) |pass| {
            @memcpy(d, d_saved);
            var eq_rows: std.ArrayList(f64) = .empty;
            defer eq_rows.deinit(g);
            var num_rows: usize = 0;

            for (0..n) |i| {
                var touches = false;
                for (cp.p_csc.ptr[i]..cp.p_csc.ptr[i + 1]) |k| {
                    if (var_to_col[cp.p_csc.index[k]] != sparse_ldl.none) {
                        touches = true;
                        break;
                    }
                }
                if (!touches) continue;
                if (num_rows >= 48) break;
                const row_start = eq_rows.items.len;
                try eq_rows.appendNTimes(g, 0.0, cols);
                for (cp.p_csc.ptr[i]..cp.p_csc.ptr[i + 1]) |k| {
                    const col = var_to_col[cp.p_csc.index[k]];
                    if (col != sparse_ldl.none) eq_rows.items[row_start + col] += cp.p_csc.value[k];
                }
                num_rows += 1;
            }

            for (src_snap.constraints.items) |r| {
                var include_row = (r.lower == r.upper);
                if (!include_row and pass == 1) {
                    var act = cert.Sum{};
                    for (r.terms) |t| act.add(t.coefficient, d[t.variable]);
                    if (std.math.isFinite(r.lower) and !act.nonNegative()) include_row = true;
                    if (std.math.isFinite(r.upper) and !act.nonPositive()) include_row = true;
                }
                if (!include_row) continue;
                var touches = false;
                for (r.terms) |t| if (var_to_col[t.variable] != sparse_ldl.none) {
                    touches = true;
                    break;
                };
                if (!touches or num_rows >= 48) continue;
                const row_start = eq_rows.items.len;
                try eq_rows.appendNTimes(g, 0.0, cols);
                for (r.terms) |t| {
                    const col = var_to_col[t.variable];
                    if (col != sparse_ldl.none) eq_rows.items[row_start + col] += t.coefficient;
                }
                num_rows += 1;
            }

            if (num_rows > 0) {
                if (try polishNullspaceExact(g, num_rows, cols, eq_rows.items, d_active, d_exact)) {
                    @memset(d, 0.0);
                    for (active_vars.items, d_exact) |j, val| d[j] = val;
                    const rec = try evaluateRecessionDirection(g, src_snap, cp.p_csc, extra_snap, d);
                    if (rec.valid) {
                        d_owned = false;
                        return d;
                    }
                }
            }
        }
        @memcpy(d, d_saved);
    }

    if (src_snap.cones.items.len > 0 or extra_snap.len > 0) {
        const d_try = try g.dupe(f64, d);
        defer g.free(d_try);
        for ([_]f64{ 1.0 + 1e-8, 1.0 + 1e-5, 1.0 + 1e-3 }) |boost| {
            @memcpy(d_try, d);
            for (src_snap.cones.items) |mc| {
                if (d_try[mc.normal] > 0.0 and !std.math.isFinite(src_snap.variables.items[mc.normal].upper)) {
                    d_try[mc.normal] *= boost;
                }
            }
            for (extra_snap) |ec| {
                const head_cnt: usize = if (ec.kind == .second_order) 1 else 2;
                for (0..head_cnt) |k| {
                    if (ec.coords[k].terms.len == 1) {
                        const t = ec.coords[k].terms[0];
                        if (t.coefficient > 0.0 and d_try[t.variable] > 0.0 and !std.math.isFinite(src_snap.variables.items[t.variable].upper)) {
                            d_try[t.variable] *= boost;
                        }
                    }
                }
            }
            const rec = try evaluateRecessionDirection(g, src_snap, cp.p_csc, extra_snap, d_try);
            if (rec.valid) {
                @memcpy(d, d_try);
                d_owned = false;
                return d;
            }
        }
    }

    return null;
}

fn tryBuildUnboundednessCertificate(
    g: Allocator,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    cp: *const CompiledProblem,
    d_in: []const f64,
    witness_in: ?[]const f64,
    tol: f64,
) !?UnboundednessCertificate {
    @setFloatMode(.strict);
    const rec = try evaluateRecessionDirection(g, src_snap, cp.p_csc, extra_snap, d_in);
    if (!rec.valid or rec.slope_hi >= 0.0) return null;

    var max_w_viol: f64 = 0.0;
    if (witness_in) |wx| {
        max_w_viol = (try computeMaxPrimalViolation(g, src_snap, extra_snap, wx)) orelse return null;
        if (max_w_viol > tol) return null;
    }

    var src_copy = try src_snap.clone(g);
    var src_copy_owned = true;
    defer if (src_copy_owned) src_copy.deinit();

    const extra_copy = try cloneExtraSnap(g, extra_snap);
    var extra_copy_owned = true;
    defer if (extra_copy_owned) {
        for (extra_copy) |*ec| ec.deinit(g);
        g.free(extra_copy);
    };

    const d_copy = try g.dupe(f64, d_in);
    var d_owned = true;
    defer if (d_owned) g.free(d_copy);

    var w_copy: ?[]f64 = null;
    var w_owned = true;
    defer if (w_owned) {
        if (w_copy) |wx| g.free(wx);
    };
    if (witness_in) |wx| {
        w_copy = try g.dupe(f64, wx);
    }

    const slope = rec.slope_hi;
    const src_slope = if (src_copy.objective_sense == .minimize) slope else -slope;

    src_copy_owned = false;
    extra_copy_owned = false;
    d_owned = false;
    w_owned = false;

    var uc = UnboundednessCertificate{
        .allocator = g,
        .source = src_copy,
        .extra_cones = extra_copy,
        .d = d_copy,
        .witness_x = w_copy,
        .certified_slope = slope,
        .source_slope = src_slope,
        .max_witness_violation = max_w_viol,
        .exact_rational_certified = rec.exact_rational_ok,
    };
    var uc_owned = true;
    defer if (uc_owned) uc.deinit();

    var tmp_extra: []ConicConstraint = undefined;
    var tmp_coords: [][]AffineExpr = undefined;
    try buildTmpExtraCones(g, extra_snap, &tmp_extra, &tmp_coords);
    defer freeTmpExtraCones(g, tmp_extra, tmp_coords);

    if (!(try uc.verify(&uc.source, tmp_extra, tol))) return null;
    uc_owned = false;
    return uc;
}

pub fn solve(m: *const model.Model, options: Options) !Solution {
    return solveWithStats(m.allocator, m, options, null);
}

/// Convenience LP barrier + certified primal-dual simplex crossover wrapper.
/// Leaves `barrier.solve` / `barrier.solveWithStats` default behavior and error sets untouched.
pub fn solveLpWithCrossover(
    g: Allocator,
    m: *const model.Model,
    barrier_options: Options,
    crossover_options: @import("crossover.zig").Options,
    barrier_stats: ?*Stats,
    crossover_stats: ?*@import("crossover.zig").Stats,
) !@import("crossover.zig").Solution {
    return @import("crossover.zig").solveLpWithCrossover(
        g,
        m,
        barrier_options,
        crossover_options,
        barrier_stats,
        crossover_stats,
    );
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

const HsdOutcome = struct {
    status: Status = .iteration_limit,
    iterations: usize = 0,
    last_p_res: f64 = model.inf,
    last_d_res: f64 = model.inf,
    cert_opt: ?BarrierCertificate = null,
    cert_inf: ?InfeasibilityCertificate = null,
    cert_unb: ?UnboundednessCertificate = null,
    witness_x: ?[]f64 = null,

    fn deinit(o: *HsdOutcome, g: Allocator) void {
        if (o.cert_opt) |*c| c.deinit();
        if (o.cert_inf) |*c| c.deinit();
        if (o.cert_unb) |*c| c.deinit();
        if (o.witness_x) |wx| g.free(wx);
        o.* = undefined;
    }
};

fn normInf(xs: []const f64) f64 {
    var m: f64 = 0.0;
    for (xs) |v| m = @max(m, @abs(v));
    return m;
}

fn dotSlice(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

/// Runs Phase-I feasibility HSD on `(Q = 0, c = 0)` sharing the exact same original constraints,
/// cones, `ClockGuard`, and timing budget. Returns either a primal-feasible `witness_x`,
/// a verified `InfeasibilityCertificate` on `orig_snap`, or a limit status.
fn runPhase1Feasibility(
    g: Allocator,
    orig_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    options: Options,
    start: i128,
    guard: *ClockGuard,
    stats: ?*Stats,
) !HsdOutcome {
    var p1_model = try orig_snap.clone(g);
    defer p1_model.deinit();
    p1_model.objective_offset = 0.0;
    for (p1_model.variables.items) |*v| v.cost = 0.0;
    p1_model.quadratic.clearRetainingCapacity();

    var cp1 = try CompiledProblem.build(g, &p1_model, extra_snap);
    defer cp1.deinit();

    const n = cp1.n;
    const x0 = try g.alloc(f64, n);
    defer g.free(x0);
    for (orig_snap.variables.items, 0..) |v, j| {
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper)) {
            x0[j] = 0.5 * (v.lower + v.upper);
        } else if (std.math.isFinite(v.lower)) {
            x0[j] = v.lower + 1.0;
        } else if (std.math.isFinite(v.upper)) {
            x0[j] = v.upper - 1.0;
        } else {
            x0[j] = 0.0;
        }
    }
    if (try computeMaxPrimalViolation(g, orig_snap, extra_snap, x0)) |viol| {
        if (viol <= options.tolerance) {
            return .{
                .status = .optimal,
                .iterations = 0,
                .last_p_res = viol,
                .last_d_res = 0.0,
                .witness_x = try g.dupe(f64, x0),
            };
        }
    }

    var eng1 = try KktEngine.init(g, &cp1, options.kkt_solver, stats);
    defer eng1.deinit();

    return runHsd(g, orig_snap, extra_snap, &cp1, &eng1, options, start, guard, stats, true);
}

/// Clarabel-style Homogeneous Self-Dual (HSD) Embedding for LP, Convex QP, SOCP, and RSOCP.
/// Reuses `cp` and `eng` (single symbolic analysis, zero allocations inside numeric LDL^T!).
fn runHsd(
    g: Allocator,
    src_snap: *const model.Model,
    extra_snap: []const OwnedCone,
    cp: *const CompiledProblem,
    eng: *KktEngine,
    options: Options,
    start: i128,
    guard: *ClockGuard,
    stats: ?*Stats,
    comptime is_phase1: bool,
) !HsdOutcome {
    @setFloatMode(.strict);
    if (stats) |s| s.hsd_invocations += 1;

    const n = cp.n;
    const m_eq = cp.m_eq;
    const m_ineq = cp.m_ineq;
    const m_soc = cp.m_soc;

    const x = try g.alloc(f64, n);
    defer g.free(x);
    const y_eq = try g.alloc(f64, m_eq);
    defer g.free(y_eq);
    const s_p = try g.alloc(f64, m_ineq);
    defer g.free(s_p);
    const z_p = try g.alloc(f64, m_ineq);
    defer g.free(z_p);
    const u_soc = try g.alloc(f64, m_soc);
    defer g.free(u_soc);
    const z_soc = try g.alloc(f64, m_soc);
    defer g.free(z_soc);

    @memset(x, 0.0);
    @memset(y_eq, 0.0);
    @memset(s_p, 1.0);
    @memset(z_p, 1.0);
    @memset(u_soc, 0.0);
    @memset(z_soc, 0.0);
    for (cp.soc_blocks) |blk| {
        u_soc[blk.offset] = 1.0;
        z_soc[blk.offset] = 1.0;
    }
    var tau_h: f64 = 1.0;
    var kappa_h: f64 = 1.0;

    const px = try g.alloc(f64, n);
    defer g.free(px);
    const p_x = try g.alloc(f64, n);
    defer g.free(p_x);
    const neg_c = try g.alloc(f64, n);
    defer g.free(neg_c);
    for (cp.c_min, neg_c) |cv, *nc| nc.* = -cv;
    const zero_comp_p = try g.alloc(f64, m_ineq);
    defer g.free(zero_comp_p);
    @memset(zero_comp_p, 0.0);
    const zero_comp_soc = try g.alloc(f64, m_soc);
    defer g.free(zero_comp_soc);
    @memset(zero_comp_soc, 0.0);

    const d_ineq = try g.alloc(f64, m_ineq);
    defer g.free(d_ineq);
    const nt_blocks = try g.alloc(NtBlock, cp.soc_blocks.len);
    defer g.free(nt_blocks);
    const w_bar_buf = try g.alloc(f64, m_soc);
    defer g.free(w_bar_buf);
    const lam_buf = try g.alloc(f64, m_soc);
    defer g.free(lam_buf);

    const r_dual = try g.alloc(f64, n);
    defer g.free(r_dual);
    const r_eq = try g.alloc(f64, m_eq);
    defer g.free(r_eq);
    const r_ineq = try g.alloc(f64, m_ineq);
    defer g.free(r_ineq);
    const r_soc = try g.alloc(f64, m_soc);
    defer g.free(r_soc);
    const r_comp_p = try g.alloc(f64, m_ineq);
    defer g.free(r_comp_p);
    const r_comp_soc = try g.alloc(f64, m_soc);
    defer g.free(r_comp_soc);

    const d_dual_c = try g.alloc(f64, n);
    defer g.free(d_dual_c);
    const d_eq_c = try g.alloc(f64, m_eq);
    defer g.free(d_eq_c);
    const d_ineq_c = try g.alloc(f64, m_ineq);
    defer g.free(d_ineq_c);
    const d_soc_c = try g.alloc(f64, m_soc);
    defer g.free(d_soc_c);

    const dx2 = try g.alloc(f64, n);
    defer g.free(dx2);
    const dy2 = try g.alloc(f64, m_eq);
    defer g.free(dy2);
    const ds_p2 = try g.alloc(f64, m_ineq);
    defer g.free(ds_p2);
    const dz_p2 = try g.alloc(f64, m_ineq);
    defer g.free(dz_p2);
    const du_soc2 = try g.alloc(f64, m_soc);
    defer g.free(du_soc2);
    const dz_soc2 = try g.alloc(f64, m_soc);
    defer g.free(dz_soc2);

    const dx1 = try g.alloc(f64, n);
    defer g.free(dx1);
    const dy1 = try g.alloc(f64, m_eq);
    defer g.free(dy1);
    const ds_p1 = try g.alloc(f64, m_ineq);
    defer g.free(ds_p1);
    const dz_p1 = try g.alloc(f64, m_ineq);
    defer g.free(dz_p1);
    const du_soc1 = try g.alloc(f64, m_soc);
    defer g.free(du_soc1);
    const dz_soc1 = try g.alloc(f64, m_soc);
    defer g.free(dz_soc1);

    const dx_aff = try g.alloc(f64, n);
    defer g.free(dx_aff);
    const dy_aff = try g.alloc(f64, m_eq);
    defer g.free(dy_aff);
    const ds_p_aff = try g.alloc(f64, m_ineq);
    defer g.free(ds_p_aff);
    const dz_p_aff = try g.alloc(f64, m_ineq);
    defer g.free(dz_p_aff);
    const du_soc_aff = try g.alloc(f64, m_soc);
    defer g.free(du_soc_aff);
    const dz_soc_aff = try g.alloc(f64, m_soc);
    defer g.free(dz_soc_aff);

    const dx = try g.alloc(f64, n);
    defer g.free(dx);
    const dy = try g.alloc(f64, m_eq);
    defer g.free(dy);
    const ds_p = try g.alloc(f64, m_ineq);
    defer g.free(ds_p);
    const dz_p = try g.alloc(f64, m_ineq);
    defer g.free(dz_p);
    const du_soc = try g.alloc(f64, m_soc);
    defer g.free(du_soc);
    const dz_soc = try g.alloc(f64, m_soc);
    defer g.free(dz_soc);

    const soc_tmp1 = try g.alloc(f64, m_soc);
    defer g.free(soc_tmp1);
    const soc_tmp2 = try g.alloc(f64, m_soc);
    defer g.free(soc_tmp2);

    const x_hat = try g.alloc(f64, n);
    defer g.free(x_hat);
    const y_hat = try g.alloc(f64, m_eq);
    defer g.free(y_hat);
    const zp_hat = try g.alloc(f64, m_ineq);
    defer g.free(zp_hat);
    const zs_hat = try g.alloc(f64, m_soc);
    defer g.free(zs_hat);
    const ray_res_buf = try g.alloc(f64, n);
    defer g.free(ray_res_buf);

    const nu_hsd: f64 = @floatFromInt(m_ineq + cp.soc_blocks.len + 1);
    var out = HsdOutcome{};
    errdefer out.deinit(g);

    var iter: usize = 0;
    while (iter <= options.max_iterations) : (iter += 1) {
        if (budgetExceeded(options, start)) {
            out.status = .time_limit;
            out.iterations = iter;
            return out;
        }

        try cp.p_csc.spmv(x, px);
        const xpx = dotSlice(x, px);

        @memset(ray_res_buf, 0.0);
        csrMulAddTranspose(cp.a_eq_csr, y_eq, 1.0, ray_res_buf);
        csrMulAddTranspose(cp.g_ineq_csr, z_p, 1.0, ray_res_buf);
        csrMulAddTranspose(cp.f_soc_csr, z_soc, -1.0, ray_res_buf);

        var d_res_raw: f64 = 0.0;
        var ray_res_norm: f64 = 0.0;
        for (0..n) |j| {
            ray_res_norm = @max(ray_res_norm, @abs(ray_res_buf[j]));
            const v = px[j] + ray_res_buf[j] + tau_h * cp.c_min[j];
            if (!std.math.isFinite(v)) {
                out.status = .numerical_limit;
                out.iterations = iter;
                return out;
            }
            d_res_raw = @max(d_res_raw, @abs(v));
            r_dual[j] = -v;
        }

        try cp.a_eq_csr.spmv(x, r_eq);
        var p_res_raw: f64 = 0.0;
        var rec_eq_norm: f64 = 0.0;
        for (0..m_eq) |i| {
            rec_eq_norm = @max(rec_eq_norm, @abs(r_eq[i]));
            r_eq[i] = tau_h * cp.b_eq[i] - r_eq[i];
            if (!std.math.isFinite(r_eq[i])) {
                out.status = .numerical_limit;
                out.iterations = iter;
                return out;
            }
            p_res_raw = @max(p_res_raw, @abs(r_eq[i]));
        }

        try cp.g_ineq_csr.spmv(x, r_ineq);
        var rec_ineq_viol: f64 = 0.0;
        for (0..m_ineq) |i| {
            if (r_ineq[i] > rec_ineq_viol) rec_ineq_viol = r_ineq[i];
            r_ineq[i] = tau_h * cp.h_ineq[i] - r_ineq[i] - s_p[i];
            if (!std.math.isFinite(r_ineq[i])) {
                out.status = .numerical_limit;
                out.iterations = iter;
                return out;
            }
            p_res_raw = @max(p_res_raw, @abs(r_ineq[i]));
        }

        try cp.f_soc_csr.spmv(x, r_soc);
        var rec_soc_viol: f64 = 0.0;
        for (cp.soc_blocks) |blk| {
            var tail_sq: f64 = 0.0;
            for (1..blk.dim) |k| tail_sq += r_soc[blk.offset + k] * r_soc[blk.offset + k];
            const viol = @sqrt(tail_sq) - r_soc[blk.offset];
            if (viol > rec_soc_viol) rec_soc_viol = viol;
        }
        for (0..m_soc) |k| {
            r_soc[k] = tau_h * cp.g_soc[k] + r_soc[k] - u_soc[k];
            if (!std.math.isFinite(r_soc[k])) {
                out.status = .numerical_limit;
                out.iterations = iter;
                return out;
            }
            p_res_raw = @max(p_res_raw, @abs(r_soc[k]));
        }

        const ctx = dotSlice(cp.c_min, x);
        const btz = dotSlice(cp.b_eq, y_eq) + dotSlice(cp.h_ineq, z_p) + dotSlice(cp.g_soc, z_soc);
        const r_phi = -(xpx / tau_h + ctx + btz + kappa_h);
        const cone_comp = dotSlice(s_p, z_p) + dotSlice(u_soc, z_soc);
        const comp_sum = cone_comp + tau_h * kappa_h;
        if (!std.math.isFinite(r_phi) or !std.math.isFinite(comp_sum)) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }
        const mu = comp_sum / nu_hsd;

        const inv_tau = if (tau_h > 1e-30) 1.0 / tau_h else 0.0;
        const p_res = if (tau_h > 1e-30) p_res_raw * inv_tau else model.inf;
        const d_res = if (tau_h > 1e-30) d_res_raw * inv_tau else model.inf;
        out.last_p_res = p_res;
        out.last_d_res = d_res;

        if (tau_h > 1e-12 and tau_h >= 0.01 * kappa_h and p_res <= options.tolerance) {
            for (x, x_hat) |xi, *xh| xh.* = xi * inv_tau;
            if (is_phase1) {
                if (try computeMaxPrimalViolation(g, src_snap, extra_snap, x_hat)) |viol| {
                    if (viol <= options.tolerance) {
                        if (!guard.check()) {
                            out.iterations = iter;
                            return out;
                        }
                        out.status = .optimal;
                        out.iterations = iter;
                        out.last_p_res = viol;
                        out.witness_x = try g.dupe(f64, x_hat);
                        return out;
                    }
                }
            } else if (d_res <= options.tolerance * 10.0 or cone_comp * inv_tau * inv_tau <= options.tolerance) {
                for (y_eq, y_hat) |yi, *yh| yh.* = yi * inv_tau;
                for (z_p, zp_hat) |zi, *zh| zh.* = zi * inv_tau;
                for (z_soc, zs_hat) |zi, *zh| zh.* = zi * inv_tau;
                const v_start = stamp(options);
                const maybe_cert = try tryBuildCertificate(g, src_snap, extra_snap, cp, x_hat, y_hat, zp_hat, zs_hat, options.tolerance);
                if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
                if (maybe_cert) |cert_val| {
                    if (!guard.check()) {
                        var dropped = cert_val;
                        dropped.deinit();
                        out.iterations = iter;
                        return out;
                    }
                    out.status = .optimal;
                    out.iterations = iter;
                    out.cert_opt = cert_val;
                    return out;
                }
            }
        }

        if (btz < -1e-12 and (kappa_h > 2.0 * tau_h or iter >= 3)) {
            if (ray_res_norm <= 1e-2 * @abs(btz)) {
                const v_start = stamp(options);
                const maybe_ic = try tryBuildInfeasibilityCertificate(g, src_snap, extra_snap, cp, y_eq, z_p, z_soc);
                if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
                if (maybe_ic) |ic_val| {
                    if (!guard.check()) {
                        var dropped = ic_val;
                        dropped.deinit();
                        out.iterations = iter;
                        return out;
                    }
                    out.status = .infeasible;
                    out.iterations = iter;
                    out.cert_inf = ic_val;
                    return out;
                }
            }
        }

        if (comptime !is_phase1) {
            if (ctx < -1e-12 and (kappa_h > 2.0 * tau_h or iter >= 3)) {
                const rec_res = @max(normInf(px), @max(rec_eq_norm, @max(rec_ineq_viol, rec_soc_viol)));
                if (rec_res <= 1e-2 * @abs(ctx)) {
                    const v_start = stamp(options);
                    const maybe_d = try tryBuildRecessionDirection(g, src_snap, extra_snap, cp, x);
                    if (stats) |s| s.verify_ns +|= elapsed(options, v_start);
                    if (maybe_d) |d_ray| {
                        defer g.free(d_ray);
                        var p1 = try runPhase1Feasibility(g, src_snap, extra_snap, options, start, guard, stats);
                        defer p1.deinit(g);
                        if (!guard.check()) {
                            out.iterations = iter;
                            return out;
                        }
                        if (p1.status == .time_limit) {
                            out.status = .time_limit;
                            out.iterations = iter;
                            return out;
                        }
                        if (p1.cert_inf) |*ic_p1| {
                            const moved = ic_p1.*;
                            p1.cert_inf = null;
                            out.status = .infeasible;
                            out.iterations = iter;
                            out.cert_inf = moved;
                            return out;
                        }
                        if (p1.witness_x) |wx| {
                            const v2_start = stamp(options);
                            const maybe_uc = try tryBuildUnboundednessCertificate(g, src_snap, extra_snap, cp, d_ray, wx, options.tolerance);
                            if (stats) |s| s.verify_ns +|= elapsed(options, v2_start);
                            if (maybe_uc) |uc_val| {
                                if (!guard.check()) {
                                    var dropped = uc_val;
                                    dropped.deinit();
                                    out.iterations = iter;
                                    return out;
                                }
                                out.status = .unbounded;
                                out.iterations = iter;
                                out.cert_unb = uc_val;
                                return out;
                            }
                        }
                    }
                }
            }
        }

        if (iter == options.max_iterations) {
            out.status = .iteration_limit;
            out.iterations = iter;
            return out;
        }

        for (0..m_ineq) |i| {
            d_ineq[i] = @min(1e15, @max(1e-15, z_p[i] / s_p[i]));
        }
        for (cp.soc_blocks, 0..) |blk, bi| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt_blocks[bi] = NtBlock.compute(u_soc[sl..el], z_soc[sl..el], w_bar_buf[sl..el], lam_buf[sl..el]);
        }

        const base_reg = @max(options.regularization, 1e-13 * (1.0 + p_res_raw + d_res_raw));
        const factored = try eng.factor(cp, s_p, z_p, d_ineq, nt_blocks, base_reg, stats);
        if (!factored) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }

        eng.solveStep(
            cp,
            s_p,
            z_p,
            nt_blocks,
            neg_c,
            cp.b_eq,
            cp.h_ineq,
            cp.g_soc,
            zero_comp_p,
            zero_comp_soc,
            dx2,
            dy2,
            ds_p2,
            dz_p2,
            du_soc2,
            dz_soc2,
            soc_tmp1,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        };

        for (0..n) |j| p_x[j] = (2.0 / tau_h) * px[j] + cp.c_min[j];
        const q_tau = (xpx / (tau_h * tau_h)) + (kappa_h / tau_h);
        const denom = dotSlice(p_x, dx2) + dotSlice(cp.b_eq, dy2) + dotSlice(cp.h_ineq, dz_p2) + dotSlice(cp.g_soc, dz_soc2) - q_tau;
        if (!std.math.isFinite(denom) or @abs(denom) < 1e-30) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }

        for (0..m_ineq) |i| r_comp_p[i] = -s_p[i] * z_p[i];
        for (0..m_soc) |k| r_comp_soc[k] = -lam_buf[k];
        const d_tau_aff = -tau_h * kappa_h;

        eng.solveStep(
            cp,
            s_p,
            z_p,
            nt_blocks,
            r_dual,
            r_eq,
            r_ineq,
            r_soc,
            r_comp_p,
            r_comp_soc,
            dx1,
            dy1,
            ds_p1,
            dz_p1,
            du_soc1,
            dz_soc1,
            soc_tmp1,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        };

        const num_aff = r_phi - (d_tau_aff / tau_h) - (dotSlice(p_x, dx1) + dotSlice(cp.b_eq, dy1) + dotSlice(cp.h_ineq, dz_p1) + dotSlice(cp.g_soc, dz_soc1));
        const dtau_aff = num_aff / denom;
        const dkappa_aff = (d_tau_aff - kappa_h * dtau_aff) / tau_h;
        if (!std.math.isFinite(dtau_aff) or !std.math.isFinite(dkappa_aff)) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }

        for (0..n) |i| dx_aff[i] = dx1[i] + dtau_aff * dx2[i];
        for (0..m_eq) |i| dy_aff[i] = dy1[i] + dtau_aff * dy2[i];
        for (0..m_ineq) |i| {
            ds_p_aff[i] = ds_p1[i] + dtau_aff * ds_p2[i];
            dz_p_aff[i] = dz_p1[i] + dtau_aff * dz_p2[i];
        }
        for (0..m_soc) |k| {
            du_soc_aff[k] = du_soc1[k] + dtau_aff * du_soc2[k];
            dz_soc_aff[k] = dz_soc1[k] + dtau_aff * dz_soc2[k];
        }

        var alpha_aff: f64 = 1.0;
        if (dtau_aff < 0.0) alpha_aff = @min(alpha_aff, -tau_h / dtau_aff);
        if (dkappa_aff < 0.0) alpha_aff = @min(alpha_aff, -kappa_h / dkappa_aff);
        for (0..m_ineq) |i| {
            if (ds_p_aff[i] < 0.0) alpha_aff = @min(alpha_aff, -s_p[i] / ds_p_aff[i]);
            if (dz_p_aff[i] < 0.0) alpha_aff = @min(alpha_aff, -z_p[i] / dz_p_aff[i]);
        }
        for (cp.soc_blocks) |blk| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            alpha_aff = @min(alpha_aff, maxStepSoc(u_soc[sl..el], du_soc_aff[sl..el]));
            alpha_aff = @min(alpha_aff, maxStepSoc(z_soc[sl..el], dz_soc_aff[sl..el]));
        }

        var comp_aff = (tau_h + alpha_aff * dtau_aff) * (kappa_h + alpha_aff * dkappa_aff);
        for (0..m_ineq) |i| comp_aff += (s_p[i] + alpha_aff * ds_p_aff[i]) * (z_p[i] + alpha_aff * dz_p_aff[i]);
        for (0..m_soc) |k| comp_aff += (u_soc[k] + alpha_aff * du_soc_aff[k]) * (z_soc[k] + alpha_aff * dz_soc_aff[k]);
        const mu_aff = @max(0.0, comp_aff / nu_hsd);
        const ratio = if (mu > 1e-30) @min(1.0, mu_aff / mu) else 0.0;
        const sigma = @max(1e-4, @min(0.95, ratio * ratio * ratio));
        const eta = 1.0 - sigma;
        const target_mu = sigma * mu;
        const damp: f64 = if (alpha_aff > 0.05) 1.0 else 0.25;

        for (0..n) |i| d_dual_c[i] = eta * r_dual[i];
        for (0..m_eq) |i| d_eq_c[i] = eta * r_eq[i];
        for (0..m_ineq) |i| {
            d_ineq_c[i] = eta * r_ineq[i];
            r_comp_p[i] = target_mu - s_p[i] * z_p[i] - damp * ds_p_aff[i] * dz_p_aff[i];
        }
        for (0..m_soc) |k| d_soc_c[k] = eta * r_soc[k];
        for (cp.soc_blocks, nt_blocks) |blk, nt| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            nt.applyWInv(du_soc_aff[sl..el], soc_tmp1[sl..el]);
            nt.applyW(dz_soc_aff[sl..el], soc_tmp2[sl..el]);
            jordanMul(soc_tmp1[sl..el], soc_tmp2[sl..el], r_comp_soc[sl..el]);
            soc_tmp1[sl] = target_mu - damp * r_comp_soc[sl];
            for (sl + 1..el) |k| soc_tmp1[k] = -damp * r_comp_soc[k];
            jordanInvSolve(lam_buf[sl..el], soc_tmp1[sl..el], r_comp_soc[sl..el]);
            for (sl..el) |k| r_comp_soc[k] -= lam_buf[k];
        }
        const d_phi_c = eta * r_phi;
        const d_tau_c = target_mu - tau_h * kappa_h - damp * dtau_aff * dkappa_aff;

        eng.solveStep(
            cp,
            s_p,
            z_p,
            nt_blocks,
            d_dual_c,
            d_eq_c,
            d_ineq_c,
            d_soc_c,
            r_comp_p,
            r_comp_soc,
            dx1,
            dy1,
            ds_p1,
            dz_p1,
            du_soc1,
            dz_soc1,
            soc_tmp1,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        };

        const num_c = d_phi_c - (d_tau_c / tau_h) - (dotSlice(p_x, dx1) + dotSlice(cp.b_eq, dy1) + dotSlice(cp.h_ineq, dz_p1) + dotSlice(cp.g_soc, dz_soc1));
        const dtau = num_c / denom;
        const dkappa = (d_tau_c - kappa_h * dtau) / tau_h;
        if (!std.math.isFinite(dtau) or !std.math.isFinite(dkappa)) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }

        for (0..n) |i| dx[i] = dx1[i] + dtau * dx2[i];
        for (0..m_eq) |i| dy[i] = dy1[i] + dtau * dy2[i];
        for (0..m_ineq) |i| {
            ds_p[i] = ds_p1[i] + dtau * ds_p2[i];
            dz_p[i] = dz_p1[i] + dtau * dz_p2[i];
        }
        for (0..m_soc) |k| {
            du_soc[k] = du_soc1[k] + dtau * du_soc2[k];
            dz_soc[k] = dz_soc1[k] + dtau * dz_soc2[k];
        }

        var alpha_max: f64 = 1.0;
        if (dtau < 0.0) alpha_max = @min(alpha_max, -tau_h / dtau);
        if (dkappa < 0.0) alpha_max = @min(alpha_max, -kappa_h / dkappa);
        for (0..m_ineq) |i| {
            if (ds_p[i] < 0.0) alpha_max = @min(alpha_max, -s_p[i] / ds_p[i]);
            if (dz_p[i] < 0.0) alpha_max = @min(alpha_max, -z_p[i] / dz_p[i]);
        }
        for (cp.soc_blocks) |blk| {
            const sl = blk.offset;
            const el = sl + blk.dim;
            alpha_max = @min(alpha_max, maxStepSoc(u_soc[sl..el], du_soc[sl..el]));
            alpha_max = @min(alpha_max, maxStepSoc(z_soc[sl..el], dz_soc[sl..el]));
        }

        const step_frac: f64 = if (mu < 1e-4) 0.995 else 0.985;
        var alpha = @min(1.0, step_frac * alpha_max);

        var backtrack: usize = 0;
        while (backtrack < 20) : (backtrack += 1) {
            var ok = (tau_h + alpha * dtau > 0.0) and (kappa_h + alpha * dkappa > 0.0);
            if (ok) {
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
            }
            if (ok) break;
            alpha *= 0.5;
        }
        if (alpha <= 1e-15) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }

        for (x, dx) |*xi, dxi| xi.* += alpha * dxi;
        for (y_eq, dy) |*yi, dyi| yi.* += alpha * dyi;
        for (s_p, ds_p) |*si, dsi| si.* = @max(1e-30, si.* + alpha * dsi);
        for (z_p, dz_p) |*zi, dzi| zi.* = @max(1e-30, zi.* + alpha * dzi);
        for (u_soc, du_soc) |*ui, dui| ui.* += alpha * dui;
        for (z_soc, dz_soc) |*zi, dzi| zi.* += alpha * dzi;
        tau_h = @max(1e-30, tau_h + alpha * dtau);
        kappa_h = @max(1e-30, kappa_h + alpha * dkappa);

        const h_scale = @max(tau_h + kappa_h, @max(normInf(x), @max(normInf(y_eq), @max(normInf(z_p), normInf(z_soc)))));
        if (!std.math.isFinite(h_scale) or h_scale <= 0.0) {
            out.status = .numerical_limit;
            out.iterations = iter;
            return out;
        }
        if (h_scale > 1e4 or h_scale < 1e-4) {
            const inv_s = 1.0 / h_scale;
            for (x) |*v| v.* *= inv_s;
            for (y_eq) |*v| v.* *= inv_s;
            for (s_p) |*v| v.* = @max(1e-30, v.* * inv_s);
            for (z_p) |*v| v.* = @max(1e-30, v.* * inv_s);
            for (u_soc) |*v| v.* *= inv_s;
            for (z_soc) |*v| v.* *= inv_s;
            tau_h = @max(1e-30, tau_h * inv_s);
            kappa_h = @max(1e-30, kappa_h * inv_s);
        }
    }

    out.status = .iteration_limit;
    out.iterations = iter;
    return out;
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

    for (cp.c_min) |cv| if (@abs(cv) > 1e150) return error.NumericOverflow;
    for (cp.b_eq) |bv| if (@abs(bv) > 1e150) return error.NumericOverflow;
    for (cp.h_ineq) |hv| if (@abs(hv) > 1e150) return error.NumericOverflow;
    for (cp.g_soc) |gv| if (@abs(gv) > 1e150) return error.NumericOverflow;

    var eng = try KktEngine.init(g, &cp, options.kkt_solver, stats);
    defer eng.deinit();

    const x = try g.alloc(f64, n);
    var x_owned = true;
    errdefer if (x_owned) g.free(x);
    @memset(x, 0.0);

    const y_eq = try g.alloc(f64, cp.m_eq);
    defer g.free(y_eq);
    @memset(y_eq, 0.0);

    const s_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(s_p);
    const z_p = try g.alloc(f64, cp.m_ineq);
    defer g.free(z_p);
    @memset(s_p, 1.0);
    @memset(z_p, 1.0);

    const u_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(u_soc);
    const z_soc = try g.alloc(f64, cp.m_soc);
    defer g.free(z_soc);

    var status: Status = .iteration_limit;
    var iter: usize = 0;
    var last_p_res: f64 = model.inf;
    var last_d_res: f64 = model.inf;

    var final_cert: ?BarrierCertificate = null;
    var final_cert_owned = true;
    errdefer if (final_cert_owned) {
        if (final_cert) |*fc| fc.deinit();
    };

    var final_inf: ?InfeasibilityCertificate = null;
    var final_inf_owned = true;
    errdefer if (final_inf_owned) {
        if (final_inf) |*ic| ic.deinit();
    };

    var final_unb: ?UnboundednessCertificate = null;
    var final_unb_owned = true;
    errdefer if (final_unb_owned) {
        if (final_unb) |*uc| uc.deinit();
    };

    var run_hsd_after = (options.hsd == .always);

    if (options.hsd != .always) {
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

        const soc_tmp1 = try g.alloc(f64, cp.m_soc);
        defer g.free(soc_tmp1);
        const soc_tmp2 = try g.alloc(f64, cp.m_soc);
        defer g.free(soc_tmp2);

        const barrier_degree = cp.m_ineq + cp.soc_blocks.len;
        const data_scale = 1.0 + @max(normInf(cp.c_min), @max(normInf(cp.b_eq), @max(normInf(cp.h_ineq), normInf(cp.g_soc))));
        const diverge_thresh = 1e7 * data_scale;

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
                if (!std.math.isFinite(v.*)) {
                    if (options.hsd == .auto) {
                        run_hsd_after = true;
                        break;
                    }
                    return error.NumericOverflow;
                }
                d_res = @max(d_res, @abs(v.*));
                v.* = -v.*;
            }
            if (run_hsd_after) break;

            try cp.a_eq_csr.spmv(x, r_eq);
            var p_res: f64 = 0;
            for (0..cp.m_eq) |i| {
                r_eq[i] = cp.b_eq[i] - r_eq[i];
                if (!std.math.isFinite(r_eq[i])) {
                    if (options.hsd == .auto) {
                        run_hsd_after = true;
                        break;
                    }
                    return error.NumericOverflow;
                }
                p_res = @max(p_res, @abs(r_eq[i]));
            }
            if (run_hsd_after) break;

            try cp.g_ineq_csr.spmv(x, r_ineq);
            for (0..cp.m_ineq) |i| {
                r_ineq[i] = cp.h_ineq[i] - r_ineq[i] - s_p[i];
                if (!std.math.isFinite(r_ineq[i])) {
                    if (options.hsd == .auto) {
                        run_hsd_after = true;
                        break;
                    }
                    return error.NumericOverflow;
                }
                p_res = @max(p_res, @abs(r_ineq[i]));
            }
            if (run_hsd_after) break;

            try cp.f_soc_csr.spmv(x, r_soc);
            for (0..cp.m_soc) |k| {
                r_soc[k] = cp.g_soc[k] + r_soc[k] - u_soc[k];
                if (!std.math.isFinite(r_soc[k])) {
                    if (options.hsd == .auto) {
                        run_hsd_after = true;
                        break;
                    }
                    return error.NumericOverflow;
                }
                p_res = @max(p_res, @abs(r_soc[k]));
            }
            if (run_hsd_after) break;

            var comp_sum: f64 = 0;
            for (s_p, z_p) |si, zi| comp_sum += si * zi;
            for (u_soc, z_soc) |ui, zi| comp_sum += ui * zi;
            if (!std.math.isFinite(comp_sum)) {
                if (options.hsd == .auto) {
                    run_hsd_after = true;
                    break;
                }
                return error.NumericOverflow;
            }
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

            if (options.hsd == .auto and options.max_iterations > 0 and iter >= 3) {
                const primal_norm = normInf(x);
                const dual_norm = @max(normInf(y_eq), @max(normInf(z_p), normInf(z_soc)));
                if (primal_norm > diverge_thresh or dual_norm > diverge_thresh or (barrier_degree == 0 and iter >= 3)) {
                    run_hsd_after = true;
                    break;
                }
            }

            if (iter == options.max_iterations) {
                status = .iteration_limit;
                if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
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
            const factored = try eng.factor(&cp, s_p, z_p, d_ineq, nt_blocks, base_reg, stats);
            if (!factored) {
                status = .numerical_limit;
                if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
                break;
            }

            if (barrier_degree == 0) {
                eng.solveStep(
                    &cp,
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
                    soc_tmp1,
                ) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    status = .numerical_limit;
                    if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
                    break;
                };
                for (x, dx) |*xi, dxi| xi.* += dxi;
                for (y_eq, dy) |*yi, dyi| yi.* += dyi;
                continue;
            }

            for (0..cp.m_ineq) |i| r_comp_p[i] = -s_p[i] * z_p[i];
            for (0..cp.m_soc) |k| r_comp_soc[k] = -lam_buf[k];

            eng.solveStep(
                &cp,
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
                soc_tmp1,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                status = .numerical_limit;
                if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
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

            eng.solveStep(
                &cp,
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
                soc_tmp1,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                status = .numerical_limit;
                if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
                break;
            };

            var alpha_max: f64 = 1.0;
            for (0..cp.m_ineq) |i| {
                if (ds_p[i] < 0) alpha_max = @min(alpha_max, -s_p[i] / ds_p[i]);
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
                if (options.hsd == .auto and options.max_iterations > 0) run_hsd_after = true;
                break;
            }

            for (x, dx) |*xi, dxi| xi.* += alpha * dxi;
            for (y_eq, dy) |*yi, dyi| yi.* += alpha * dyi;
            for (s_p, ds_p) |*si, dsi| si.* = @max(1e-30, si.* + alpha * dsi);
            for (z_p, dz_p) |*zi, dzi| zi.* = @max(1e-30, zi.* + alpha * dzi);
            for (u_soc, du_soc) |*ui, dui| ui.* += alpha * dui;
            for (z_soc, dz_soc) |*zi, dzi| zi.* += alpha * dzi;

            for (x) |xi| {
                if (!std.math.isFinite(xi) or @abs(xi) > 1e150) {
                    if (options.hsd == .auto) {
                        run_hsd_after = true;
                        break;
                    }
                    return error.NumericOverflow;
                }
            }
            if (run_hsd_after) break;
        }
    }

    if (run_hsd_after and final_cert == null and status != .time_limit and guard.check()) {
        var hsd_res = try runHsd(g, src_snap, extra_snap, &cp, &eng, options, start, guard, stats, false);
        defer hsd_res.deinit(g);
        iter += hsd_res.iterations;
        status = hsd_res.status;
        last_p_res = hsd_res.last_p_res;
        last_d_res = hsd_res.last_d_res;
        if (hsd_res.cert_opt) |*c| {
            final_cert = c.*;
            hsd_res.cert_opt = null;
        } else if (hsd_res.cert_inf) |*c| {
            final_inf = c.*;
            hsd_res.cert_inf = null;
        } else if (hsd_res.cert_unb) |*c| {
            final_unb = c.*;
            hsd_res.cert_unb = null;
        }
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

    if (final_inf) |*ic| {
        const v_start = stamp(options);
        const ok = ic.verify(m, options.conic_constraints) catch |err| {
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

        @memset(x, 0.0);
        for (0..m_rows) |r| y_out[r] = ic.y_row_lower[r] - ic.y_row_upper[r];
        const dr = ic.max_ray_residual;
        const src_inf: f64 = if (src_snap.objective_sense == .minimize) model.inf else -model.inf;
        const ic_moved = ic.*;
        final_inf = null;
        final_inf_owned = false;
        x_owned = false;
        y_owned = false;
        if (stats) |s| {
            s.certified += 1;
            s.certified_infeasible += 1;
        }

        return .{
            .allocator = g,
            .status = .infeasible,
            .x = x,
            .y = y_out,
            .objective = model.inf,
            .dual_bound = model.inf,
            .source_objective = src_inf,
            .source_dual_bound = src_inf,
            .duality_gap = model.inf,
            .iterations = iter,
            .primal_residual = model.inf,
            .dual_residual = dr,
            .infeasibility_certificate = ic_moved,
        };
    }

    if (final_unb) |*uc| {
        const v_start = stamp(options);
        const ok = uc.verify(m, options.conic_constraints, options.tolerance) catch |err| {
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
        if (!ok or uc.witness_x == null) return error.UncertifiedSolution;

        @memcpy(x, uc.witness_x.?);
        @memset(y_out, 0.0);
        const pr = uc.max_witness_violation;
        const src_unb: f64 = if (src_snap.objective_sense == .minimize) -model.inf else model.inf;
        const uc_moved = uc.*;
        final_unb = null;
        final_unb_owned = false;
        x_owned = false;
        y_owned = false;
        if (stats) |s| {
            s.certified += 1;
            s.certified_unbounded += 1;
        }

        return .{
            .allocator = g,
            .status = .unbounded,
            .x = x,
            .y = y_out,
            .objective = -model.inf,
            .dual_bound = -model.inf,
            .source_objective = src_unb,
            .source_dual_bound = src_unb,
            .duality_gap = model.inf,
            .iterations = iter,
            .primal_residual = pr,
            .dual_residual = model.inf,
            .unboundedness_certificate = uc_moved,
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
        for (cp.p_csc.ptr[i]..cp.p_csc.ptr[i + 1]) |k| {
            obj_est += 0.5 * cp.p_csc.value[k] * x[i] * x[cp.p_csc.index[k]];
        }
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
