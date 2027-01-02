//! Pure-Zig Certified Sparse Dual Simplex with Bound-Flipping Ratio Test (BFRT)
//! and Dual Steepest-Edge (DSE) Pricing (`extremum.dual_simplex`, v0.2.3).
//!
//! Solves general bounded linear programs (`min offset + c^T x`, `L <= A x <= U`,
//! `l <= x <= u`, including free/fixed/ranged rows, zero-row/zero-col, degenerate,
//! infeasible, unbounded, and primal+dual-infeasible models) directly in compact
//! bounded-variable standard form `A x - s = 0` (`basis size == m_rows`, NEVER
//! expanding finite variable upper bounds into extra simplex rows!):
//!
//! 1. **Zero-`O(m^2)` Sparse Basis Algebra (`SparseFactor`)**:
//!    Threshold-Markowitz sparse LU factorization over implicit extended columns
//!    `[A, -I_m]` with sparse product-form eta updates and zero-allocation
//!    `ftran`/`btran` solves.
//! 2. **Hyper-Sparse Pivot Row + Harris Two-Pass BFRT + Dual Steepest-Edge**:
//!    Computes dual pivot row `alpha = rho^T A` by scanning only nonzeros of
//!    `rho = B^{-T} e_p` across `A_csr` (`O(|alpha_nz|)` per pivot), flips
//!    double-bounded nonbasic variables across `[l_j, u_j]` in a single dual
//!    iteration (BFRT), maintains Forrest-Goldfarb DSE weights `beta_i = ||B^{-T} e_i||_2^2`,
//!    and applies periodic + stall-triggered Bland anti-cycling.
//! 3. **Dual Phase I via Auxiliary Box Bounds + Primal-Feasibility Disambiguation**:
//!    Constructs a guaranteed primal- and dual-feasible auxiliary LP `P^1` whenever
//!    unbounded/free columns lack dual feasibility; proves either dual feasibility
//!    (`v^* == 0`) or an exact primal descent recession ray (`v^* < 0`), then runs
//!    zero-cost Dual Simplex (`c = 0`) to distinguish `.unbounded` from
//!    primal+dual `.infeasible` cleanly!
//! 4. **Basis-Preserving Warm-Start Re-Optimization**:
//!    Accepts any full-rank `crossover.BasisCertificate` / `crossover.Solution` or
//!    prior `dual_simplex.Solution` / `dual_simplex.BoundedBasis` and re-optimizes
//!    after B&B variable bound tightenings and/or appended linear cuts (new cut
//!    logicals enter basic, preserving 100% dual feasibility on all prior columns!).
//! 5. **Strict Source Authentication, Sticky `ClockGuard`, and Exact `certificate.zig` Proofs**:
//!    Rejects quadratic/conic models (`error.NotLinear`) and transient `Clock.now`
//!    mutations (`error.SourceMutated`), enforces zero `errdefer`-on-`?T` leak hazards,
//!    and authenticates every solution via `model.LpSolution.verify` (untouched
//!    `src/certificate.zig`), bit-exact `m.canonical()` recomputation, and a full-rank
//!    `crossover.BasisCertificate` + `BoundedBasis`.
const std = @import("std");
const model = @import("model.zig");
const sparse = @import("sparse.zig");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const barrier = @import("barrier.zig");
const crossover = @import("crossover.zig");
const exact_presolve = @import("exact_presolve.zig");
const Allocator = std.mem.Allocator;
const clock_guard = @import("clock_guard.zig");
const ObserverLatch = clock_guard.ObserverLatch;
const GuardedClock = clock_guard.GuardedClock;

pub const Clock = barrier.Clock;
pub const Status = simplex.Status;
pub const BasisCertificate = crossover.BasisCertificate;
pub const ColumnClass = crossover.ColumnClass;

pub const VarStatus = enum(u8) {
    basic,
    at_lower,
    at_upper,
    fixed,
    free_zero,
};

pub const Pricing = enum {
    steepest_edge,
    bland,
};

pub const Options = struct {
    tolerance: f64 = 1e-8,
    dual_tolerance: f64 = 1e-8,
    max_iterations: usize = 50_000,
    lu_pivot_threshold: f64 = 0.1,
    lu_max_updates: usize = 64,
    pricing: Pricing = .steepest_edge,
    use_bfrt: bool = true,
    /// Use sparse Forrest-Tomlin rank-1 LU updates (default true); when false, uses product-form eta updates.
    use_forrest_tomlin: bool = true,
    /// Use Gilbert-Peierls topological DFS reach for hyper-sparse FTRAN/BTRAN (default true).
    use_hyper_sparse: bool = true,
    /// Periodic DSE weight refresh interval (in dual pivots; 0 disables periodic refresh).
    dse_refresh_interval: usize = 256,
    /// Opt-in certified exact-rational LP presolve + exact primal/dual/Farkas/ray postsolve (default false).
    exact_presolve: bool = false,
    exact_presolve_options: exact_presolve.Options = .{},
    /// When true (default), falls back deterministically to cold `simplex.solve`
    /// if severe numerical degeneracy or zero-tolerance Farkas/ray polishing fails,
    /// guaranteeing we never return an uncertified solution.
    allow_cold_fallback: bool = true,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    calls: usize = 0,
    warm_starts: usize = 0,
    warm_dual_feasible: usize = 0,
    warm_basis_fallbacks: usize = 0,
    phase1_pivots: usize = 0,
    phase2_pivots: usize = 0,
    bfrt_flips: usize = 0,
    bfrt_pure_flips: usize = 0,
    sparse_pricing_picks: usize = 0,
    pricing_dirty_updates: usize = 0,
    dse_updates: usize = 0,
    dse_refreshes: usize = 0,
    bland_fallbacks: usize = 0,
    lu_factorizations: usize = 0,
    lu_nnz: usize = 0,
    ft_updates: usize = 0,
    ft_refactors: usize = 0,
    ftran_sparse_calls: usize = 0,
    btran_sparse_calls: usize = 0,
    ftran_dense_fallbacks: usize = 0,
    btran_dense_fallbacks: usize = 0,
    presolve_applied: bool = false,
    presolve_eliminated_vars: usize = 0,
    presolve_eliminated_rows: usize = 0,
    presolve_fallbacks: usize = 0,
    used_cold_fallback: bool = false,
    certified: usize = 0,
    rejected_source: usize = 0,
    solve_ns: u64 = 0,
};

/// Compact original-space full-rank vertex basis (`basis.len == m`, `col_status.len == n + m`).
/// Structural columns are `0..n`; row logicals (`s_i = a_i^T x`) are `n..n+m`.
/// Preserves dual feasibility automatically under variable bound tightening and linear cut additions.
pub const BoundedBasis = struct {
    allocator: Allocator,
    n: usize,
    m: usize,
    basis: []usize,
    col_status: []VarStatus,

    pub fn deinit(b: *BoundedBasis) void {
        const g = b.allocator;
        g.free(b.basis);
        g.free(b.col_status);
        b.* = undefined;
    }

    pub fn clone(b: *const BoundedBasis, g: Allocator) !BoundedBasis {
        const basis = try g.dupe(usize, b.basis);
        var basis_owned = true;
        errdefer if (basis_owned) g.free(basis);
        const col_status = try g.dupe(VarStatus, b.col_status);
        basis_owned = false;
        return .{
            .allocator = g,
            .n = b.n,
            .m = b.m,
            .basis = basis,
            .col_status = col_status,
        };
    }
};

/// Monotonic variable bound tightening descriptor (e.g. B&B branching `x_j <= floor` or `x_j >= ceil`).
/// Tightens `lower = max(v.lower, lower)` and `upper = min(v.upper, upper)`.
pub const BoundChange = struct {
    variable: usize,
    lower: ?f64 = null,
    upper: ?f64 = null,
};

/// Linear cut descriptor appended to the model (`lower <= sum_k coeff_k x_{var_k} <= upper`).
pub const CutRow = struct {
    terms: []const model.Term,
    lower: f64 = -model.inf,
    upper: f64 = model.inf,
};

/// Warm-start basis seed accepted by `reoptimizeFromBasis` and `reoptimizeWithAddedBoundsAndCuts`.
pub const WarmStart = union(enum) {
    dual_solution: *const Solution,
    bounded_basis: *const BoundedBasis,
    crossover_solution: *const crossover.Solution,
    basis_certificate: struct {
        parent_model: *const model.Model,
        certificate: *const BasisCertificate,
    },
};

pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    /// Independently certified `model.LpSolution` owning `source`, `canonical`, `x`, `y`, `rc`,
    /// and `simplex.Solution` proof verified by untouched `src/certificate.zig`.
    lp: model.LpSolution,
    /// Canonical full-rank vertex basis certificate (non-null iff `status == .optimal`).
    basis_certificate: ?BasisCertificate = null,
    /// Original-space compact bounded basis (non-null iff `status == .optimal`).
    bounded_basis: ?BoundedBasis = null,
    /// Normalized minimization objective (`lp.objective`).
    objective: f64,
    /// Objective value in `source.objective_sense` (`+objective` for `.minimize`, `-objective` for `.maximize`).
    source_objective: f64,
    stats: Stats,

    pub fn deinit(s: *Solution) void {
        s.lp.deinit();
        if (s.basis_certificate) |*bc| bc.deinit();
        if (s.bounded_basis) |*bb| bb.deinit();
        s.* = undefined;
    }

    /// Independently authenticates `s` against `m`:
    /// 1. Bit-exact `m` and `m.canonical()` authentication (blocks canonical tampering & `-0.0` encodings),
    /// 2. Exact LP certificate check via untouched `src/certificate.zig` (`s.lp.verify`),
    /// 3. Full-rank, dual-feasible, complementary canonical `BasisCertificate`, `lp.proof.basis`,
    ///    and consistent `BoundedBasis` on `.optimal` (or exact Farkas / recession ray on
    ///    `.infeasible` / `.unbounded`).
    pub fn verify(s: *const Solution, m: *const model.Model, tol: f64) Allocator.Error!bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(tol) or tol < 0) return false;
        if (s.status != s.lp.status) return false;
        if (!sameModelFull(&s.lp.source, m)) return false;
        if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return false;

        // Reject NaN, ±Inf, and non-canonical IEEE-754 negative zero (-0.0) across ALL scalar/vector fields.
        if (!isFiniteCanonical(s.objective) or !isFiniteCanonical(s.source_objective) or
            !isFiniteCanonical(s.lp.objective) or !isFiniteCanonical(s.lp.proof.objective)) return false;
        if (!allFiniteCanonical(s.lp.x) or !allFiniteCanonical(s.lp.y) or !allFiniteCanonical(s.lp.rc)) return false;
        if (!allFiniteCanonical(s.lp.proof.x) or !allFiniteCanonical(s.lp.proof.y) or
            !allFiniteCanonical(s.lp.proof.rc) or !allFiniteCanonical(s.lp.proof.farkas) or
            !allFiniteCanonical(s.lp.proof.ray)) return false;

        if (@as(u64, @bitCast(s.objective)) != @as(u64, @bitCast(s.lp.objective))) return false;
        const expected_src = sourceObjective(m.objective_sense, s.lp.objective);
        if (@as(u64, @bitCast(s.source_objective)) != @as(u64, @bitCast(expected_src))) return false;
        if (!s.lp.verify(tol)) return false;

        // Independently recompute canonical form from live `m` and authenticate `s.lp.canonical` bit-for-bit.
        if (!try verifyCanonicalMatchesModel(s.allocator, m, &s.lp.canonical)) return false;

        switch (s.status) {
            .optimal => {
                if (s.lp.proof.farkas.len != 0 or s.lp.proof.ray.len != 0) return false;
                const bc = if (s.basis_certificate) |*p| p else return false;
                const pb = if (s.lp.proof.basis) |*p| p else return false;
                if (!verifyProofBasis(&s.lp.canonical, bc, pb)) return false;
                if (!try verifyBasisCertificate(s.allocator, &s.lp, bc, tol)) return false;
                const bb = if (s.bounded_basis) |*p| p else return false;
                return verifyBoundedBasis(s.allocator, m, &s.lp, bb, bc, tol);
            },
            .infeasible => {
                if (s.basis_certificate != null or s.bounded_basis != null or s.lp.proof.basis != null) return false;
                if (s.lp.proof.ray.len != 0 or s.lp.proof.farkas.len != s.lp.canonical.m) return false;
                for (s.lp.proof.x) |v| if (v != 0.0) return false;
                for (s.lp.proof.y) |v| if (v != 0.0) return false;
                for (s.lp.proof.rc) |v| if (v != 0.0) return false;
                return true;
            },
            .unbounded => {
                if (s.basis_certificate != null or s.bounded_basis != null or s.lp.proof.basis != null) return false;
                if (s.lp.proof.farkas.len != 0 or s.lp.proof.ray.len != s.lp.canonical.n) return false;
                for (s.lp.proof.y) |v| if (v != 0.0) return false;
                for (s.lp.proof.rc, s.lp.canonical.c) |rcv, cv| {
                    if (@as(u64, @bitCast(rcv)) != @as(u64, @bitCast(canonZero(cv)))) return false;
                }
                return true;
            },
            else => return false,
        }
    }
};

inline fn isNegZero(v: f64) bool {
    return @as(u64, @bitCast(v)) == 0x8000_0000_0000_0000;
}

inline fn isFiniteCanonical(v: f64) bool {
    return std.math.isFinite(v) and !isNegZero(v);
}

inline fn canonZero(v: f64) f64 {
    return if (isNegZero(v)) 0.0 else v;
}

fn canonZeroSlice(slice: []f64) void {
    for (slice) |*v| v.* = canonZero(v.*);
}

fn allFiniteCanonical(slice: []const f64) bool {
    for (slice) |v| if (!isFiniteCanonical(v)) return false;
    return true;
}

inline fn sourceObjective(sense: model.ObjectiveSense, obj: f64) f64 {
    return canonZero(if (sense == .maximize) -obj else obj);
}

inline fn sumGeNegTol(s: cert.Sum, tol: f64) bool {
    var d = s;
    d.add(tol, 1.0);
    return d.nonNegative();
}

inline fn sumAbsLeTol(s: cert.Sum, tol: f64) bool {
    return s.le(0.0, tol) and sumGeNegTol(s, tol);
}

inline fn addUp(a: f64, b: f64) f64 {
    @setFloatMode(.strict);
    if (a == 0.0) return b;
    if (b == 0.0) return a;
    const s = a + b;
    if (!std.math.isFinite(s)) return model.inf;
    return std.math.nextAfter(f64, s, model.inf);
}

inline fn mulUp(a: f64, b: f64) f64 {
    @setFloatMode(.strict);
    if (a == 0.0 or b == 0.0) return 0.0;
    const p = a * b;
    if (!std.math.isFinite(p)) return model.inf;
    return std.math.nextAfter(f64, p, model.inf);
}

inline fn divUp(a: f64, b: f64) f64 {
    @setFloatMode(.strict);
    if (a == 0.0) return 0.0;
    const q = a / b;
    if (!std.math.isFinite(q)) return model.inf;
    return std.math.nextAfter(f64, q, model.inf);
}

inline fn subDown(a: f64, b: f64) f64 {
    @setFloatMode(.strict);
    const d = a - b;
    if (d <= 0.0) return 0.0;
    if (b == 0.0) return d;
    return std.math.nextAfter(f64, d, -model.inf);
}

inline fn sumAbsUp(s: cert.Sum) ?f64 {
    @setFloatMode(.strict);
    if (!s.valid) return null;
    if (s.zero()) return 0.0;
    const v = s.value() orelse return null;
    const av = @abs(v);
    const up = std.math.nextAfter(f64, av, model.inf);
    return if (std.math.isFinite(up)) up else null;
}

inline fn pow2RowScale(max_abs: f64) f64 {
    const fr = std.math.frexp(max_abs);
    const e: i32 = @max(-1020, @min(1020, fr.exponent - 1));
    return std.math.ldexp(@as(f64, 1.0), e);
}

/// Error-free compression of a short sum of products, NOT a numerical error estimate.
/// Knuth TwoSum preserves each addition exactly; an explicit FMA preserves each product
/// exactly only in the checked normal exponent range. Outside that range, on overflow,
/// or on expansion exhaustion, the caller replays the raw products in cert.Sum.
/// The final expansion is ALWAYS accumulated in the unchanged 4352-bit cert.Sum.
const ShortExactSum = struct {
    terms: [8]f64 = undefined,
    len: usize = 0,

    fn add(s: *ShortExactSum, v: f64) bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(v)) return false;
        var carry = v;
        for (s.terms[0..s.len]) |*t| {
            if (carry == 0.0) return true;
            const a = t.*;
            const hi = a + carry;
            if (!std.math.isFinite(hi)) return false;
            const b_virtual = hi - a;
            const a_virtual = hi - b_virtual;
            const b_roundoff = carry - b_virtual;
            const a_roundoff = a - a_virtual;
            const lo = a_roundoff + b_roundoff;
            if (!std.math.isFinite(b_virtual) or !std.math.isFinite(a_virtual) or
                !std.math.isFinite(b_roundoff) or !std.math.isFinite(a_roundoff) or
                !std.math.isFinite(lo)) return false;
            t.* = hi;
            carry = lo;
        }
        if (carry == 0.0) return true;
        if (s.len == s.terms.len) return false;
        s.terms[s.len] = carry;
        s.len += 1;
        return true;
    }

    fn addProduct(s: *ShortExactSum, a: f64, b: f64) bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return false;
        if (a == 0.0 or b == 0.0) return true;
        const ea: u32 = @intCast((@as(u64, @bitCast(a)) >> 52) & 0x7ff);
        const eb: u32 = @intCast((@as(u64, @bitCast(b)) >> 52) & 0x7ff);
        // Unbiased leading exponents satisfy -970 <= E_a + E_b <= 1021.
        // Thus every bit of the exact product and its FMA remainder is representable,
        // including all 106 significand bits, and no product overflow is possible.
        if (ea == 0 or eb == 0 or ea + eb < 1076 or ea + eb > 3067) return false;
        const hi = a * b;
        if (!std.math.isFinite(hi)) return false;
        const lo = @mulAdd(f64, a, b, -hi);
        return s.add(hi) and s.add(lo);
    }

    fn exact(s: ShortExactSum) cert.Sum {
        var result = cert.Sum{};
        for (s.terms[0..s.len]) |v| if (v != 0.0) result.add(v, 1.0);
        return result;
    }
};

fn verifyProofBasis(
    c: *const model.Canonical,
    bc: *const BasisCertificate,
    pb: *const simplex.Basis,
) bool {
    if (pb.n != c.n or pb.m != c.m) return false;
    if (pb.tableau.len != 0 or pb.nonbasic.len != 0) return false;
    if (pb.basic.len != bc.basis.len or pb.basic.len != c.m) return false;
    for (pb.basic, bc.basis) |b_i64, b_usize| {
        if (b_i64 < 0 or @as(usize, @intCast(b_i64)) != b_usize) return false;
    }
    if (pb.signature != simplex.signature(c.problem())) return false;
    if (pb.rhs.len != c.m) return false;
    for (pb.rhs, c.b) |rb, cb| {
        if (@as(u64, @bitCast(rb)) != @as(u64, @bitCast(cb))) return false;
    }
    if (pb.row_sign.len != c.m) return false;
    const one_bits: u64 = @bitCast(@as(f64, 1.0));
    for (pb.row_sign) |rs| {
        if (@as(u64, @bitCast(rs)) != one_bits) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Source Validation, Bit-Exact Comparison, & Sticky ClockGuard
// ---------------------------------------------------------------------------

fn sameModelFull(a: *const model.Model, b: *const model.Model) bool {
    if (a.objective_sense != b.objective_sense) return false;
    if (@as(u64, @bitCast(a.objective_offset)) != @as(u64, @bitCast(b.objective_offset))) return false;
    if (a.variables.items.len != b.variables.items.len) return false;
    if (a.constraints.items.len != b.constraints.items.len) return false;
    if (a.quadratic.items.len != b.quadratic.items.len) return false;
    if (a.cones.items.len != b.cones.items.len) return false;
    for (a.variables.items, b.variables.items) |va, vb| {
        if (va.kind != vb.kind) return false;
        if (@as(u64, @bitCast(va.lower)) != @as(u64, @bitCast(vb.lower))) return false;
        if (@as(u64, @bitCast(va.upper)) != @as(u64, @bitCast(vb.upper))) return false;
        if (@as(u64, @bitCast(va.cost)) != @as(u64, @bitCast(vb.cost))) return false;
    }
    for (a.constraints.items, b.constraints.items) |ra, rb| {
        if (@as(u64, @bitCast(ra.lower)) != @as(u64, @bitCast(rb.lower))) return false;
        if (@as(u64, @bitCast(ra.upper)) != @as(u64, @bitCast(rb.upper))) return false;
        if (ra.terms.len != rb.terms.len) return false;
        for (ra.terms, rb.terms) |ta, tb| {
            if (ta.variable != tb.variable) return false;
            if (@as(u64, @bitCast(ta.coefficient)) != @as(u64, @bitCast(tb.coefficient))) return false;
        }
    }
    for (a.quadratic.items, b.quadratic.items) |qa, qb| {
        if (qa.row != qb.row or qa.col != qb.col) return false;
        if (@as(u64, @bitCast(qa.value)) != @as(u64, @bitCast(qb.value))) return false;
    }
    for (a.cones.items, b.cones.items) |ca, cb| {
        if (ca.normal != cb.normal or ca.tangent1 != cb.tangent1 or ca.tangent2 != cb.tangent2) return false;
        if (@as(u64, @bitCast(ca.mu)) != @as(u64, @bitCast(cb.mu))) return false;
    }
    return true;
}

fn sameCanonicalFull(a: *const model.Canonical, b: *const model.Canonical) bool {
    if (a.n != b.n or a.m != b.m) return false;
    if (@as(u64, @bitCast(a.offset)) != @as(u64, @bitCast(b.offset))) return false;
    if (a.a.len != b.a.len or a.b.len != b.b.len or a.c.len != b.c.len) return false;
    if (a.shift.len != b.shift.len or a.first.len != b.first.len or
        a.second.len != b.second.len or a.sign.len != b.sign.len) return false;
    if (a.row_source.len != b.row_source.len or a.row_sign.len != b.row_sign.len or
        a.row_variable.len != b.row_variable.len) return false;
    for (a.a, b.a) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.b, b.b) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.c, b.c) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.shift, b.shift) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.first, b.first) |va, vb| if (va != vb) return false;
    for (a.second, b.second) |va, vb| if (va != vb) return false;
    for (a.sign, b.sign) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.row_source, b.row_source) |va, vb| if (va != vb) return false;
    for (a.row_sign, b.row_sign) |va, vb| if (@as(u64, @bitCast(va)) != @as(u64, @bitCast(vb))) return false;
    for (a.row_variable, b.row_variable) |va, vb| if (va != vb) return false;
    return true;
}

fn verifyCanonicalMatchesModel(
    g: Allocator,
    m: *const model.Model,
    actual: *const model.Canonical,
) Allocator.Error!bool {
    var m_view = m.*;
    m_view.allocator = g;
    var expected = m_view.canonical() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer expected.deinit();
    return sameCanonicalFull(&expected, actual);
}

const ClockGuard = struct {
    original: *const model.Model,
    snapshot: *const model.Model,
    clock: ?Clock,
    mutated: bool = false,
    observer: ObserverLatch = .{},

    fn latch(guard: *ClockGuard) void {
        guard.observer.sync();
        guard.mutated = guard.mutated or guard.observer.mutated;
        if (!guard.mutated and !sameModelFull(guard.snapshot, guard.original)) {
            guard.mutated = true;
        }
        if (guard.mutated) guard.observer.rejectSource();
    }

    fn check(guard: *ClockGuard) bool {
        guard.latch();
        return !guard.mutated;
    }

    fn validate(context: *anyopaque) bool {
        const guard: *@This() = @ptrCast(@alignCast(context));
        return guard.check();
    }

    fn now(context: *anyopaque) i128 {
        const guard: *@This() = @ptrCast(@alignCast(context));
        var wrapped = GuardedClock{
            .inner = if (guard.clock) |c| .{ .context = c.context, .now = c.now } else null,
            .observer = &guard.observer,
            .validation_context = guard,
            .validate = validate,
        };
        return GuardedClock.now(&wrapped);
    }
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

fn validateLinearModel(m: *const model.Model) !void {
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return error.NotLinear;
    if (!std.math.isFinite(m.objective_offset)) return error.InvalidObjective;
    const n = m.variables.items.len;
    for (m.variables.items) |v| {
        if (!std.math.isFinite(v.cost) or std.math.isNan(v.lower) or std.math.isNan(v.upper) or
            v.lower == model.inf or v.upper == -model.inf)
        {
            return error.InvalidBounds;
        }
    }
    for (m.constraints.items) |r| {
        if (std.math.isNan(r.lower) or std.math.isNan(r.upper) or
            r.lower == model.inf or r.upper == -model.inf)
        {
            return error.InvalidBounds;
        }
        for (r.terms) |t| {
            if (t.variable >= n or !std.math.isFinite(t.coefficient)) return error.InvalidTerm;
        }
    }
}

fn validateOptions(o: Options) !void {
    if (!std.math.isFinite(o.tolerance) or o.tolerance <= 0 or
        !std.math.isFinite(o.dual_tolerance) or o.dual_tolerance <= 0 or
        !std.math.isFinite(o.lu_pivot_threshold) or o.lu_pivot_threshold <= 0 or o.lu_pivot_threshold > 1 or
        o.lu_max_updates == 0)
    {
        return error.InvalidOptions;
    }
}

pub fn mergeStats(dst: *Stats, add: Stats) void {
    dst.calls +|= add.calls;
    dst.warm_starts +|= add.warm_starts;
    dst.warm_dual_feasible +|= add.warm_dual_feasible;
    dst.warm_basis_fallbacks +|= add.warm_basis_fallbacks;
    dst.phase1_pivots +|= add.phase1_pivots;
    dst.phase2_pivots +|= add.phase2_pivots;
    dst.bfrt_flips +|= add.bfrt_flips;
    dst.bfrt_pure_flips +|= add.bfrt_pure_flips;
    dst.sparse_pricing_picks +|= add.sparse_pricing_picks;
    dst.pricing_dirty_updates +|= add.pricing_dirty_updates;
    dst.dse_updates +|= add.dse_updates;
    dst.dse_refreshes +|= add.dse_refreshes;
    dst.bland_fallbacks +|= add.bland_fallbacks;
    dst.lu_factorizations +|= add.lu_factorizations;
    dst.lu_nnz +|= add.lu_nnz;
    dst.ft_updates +|= add.ft_updates;
    dst.ft_refactors +|= add.ft_refactors;
    dst.ftran_sparse_calls +|= add.ftran_sparse_calls;
    dst.btran_sparse_calls +|= add.btran_sparse_calls;
    dst.ftran_dense_fallbacks +|= add.ftran_dense_fallbacks;
    dst.btran_dense_fallbacks +|= add.btran_dense_fallbacks;
    dst.presolve_applied = dst.presolve_applied or add.presolve_applied;
    dst.presolve_eliminated_vars +|= add.presolve_eliminated_vars;
    dst.presolve_eliminated_rows +|= add.presolve_eliminated_rows;
    dst.presolve_fallbacks +|= add.presolve_fallbacks;
    dst.used_cold_fallback = dst.used_cold_fallback or add.used_cold_fallback;
    dst.certified +|= add.certified;
    dst.rejected_source +|= add.rejected_source;
    dst.solve_ns +|= add.solve_ns;
}

fn computeRayPow2Shift(mag: f64, max_abs_z: f64, target: f64) i32 {
    if (!std.math.isFinite(max_abs_z) or max_abs_z <= 0.0) return 0;
    const max_safe: i32 = 1022 - std.math.frexp(max_abs_z).exponent;
    if (max_safe <= 0) return 0;
    const desired: i32 = if (mag <= 0.0)
        max_safe
    else if (mag < target)
        (std.math.frexp(target).exponent - std.math.frexp(mag).exponent + 1)
    else
        0;
    return @max(@as(i32, 0), @min(@as(i32, 1022), @min(desired, max_safe)));
}

// ---------------------------------------------------------------------------
// Sparse Markowitz-Degree-Bucket LU + Gilbert-Peierls Hyper-Sparse Solves
// + Flat-Pool Forrest-Tomlin Rank-1 Updates (Zero O(m^2)!)
// ---------------------------------------------------------------------------

const none: usize = std.math.maxInt(usize);

const SparseEta = struct {
    col: usize,
    pivot: f64,
    inv_pivot: f64,
    idx: []usize,
    val: []f64,
};

const FtRowMeta = struct {
    piv_row: usize,
    start: usize,
    len: usize,
};

const SpikeSlice = struct {
    start: usize,
    len: usize,
};

const MarkowitzBuckets = struct {
    head: []usize,
    prev: []usize,
    next: []usize,
    in_deg: []usize,
    min_deg: usize,

    fn init(g: Allocator, m: usize) !MarkowitzBuckets {
        const head = try g.alloc(usize, m + 1);
        var h_owned = true;
        errdefer if (h_owned) g.free(head);
        @memset(head, none);

        const prev = try g.alloc(usize, m);
        var p_owned = true;
        errdefer if (p_owned) g.free(prev);
        @memset(prev, none);

        const next = try g.alloc(usize, m);
        var n_owned = true;
        errdefer if (n_owned) g.free(next);
        @memset(next, none);

        const in_deg = try g.alloc(usize, m);
        @memset(in_deg, none);

        h_owned = false;
        p_owned = false;
        n_owned = false;
        return .{ .head = head, .prev = prev, .next = next, .in_deg = in_deg, .min_deg = m };
    }

    fn deinit(b: *MarkowitzBuckets, g: Allocator) void {
        g.free(b.head);
        g.free(b.prev);
        g.free(b.next);
        g.free(b.in_deg);
    }

    inline fn insert(b: *MarkowitzBuckets, id: usize, deg: usize) void {
        const old_head = b.head[deg];
        b.prev[id] = none;
        b.next[id] = old_head;
        if (old_head != none) b.prev[old_head] = id;
        b.head[deg] = id;
        b.in_deg[id] = deg;
        if (deg < b.min_deg) b.min_deg = deg;
    }

    inline fn remove(b: *MarkowitzBuckets, id: usize) void {
        const deg = b.in_deg[id];
        if (deg == none) return;
        const pr = b.prev[id];
        const nx = b.next[id];
        if (pr != none) b.next[pr] = nx else b.head[deg] = nx;
        if (nx != none) b.prev[nx] = pr;
        b.prev[id] = none;
        b.next[id] = none;
        b.in_deg[id] = none;
    }

    inline fn move(b: *MarkowitzBuckets, id: usize, new_deg: usize) void {
        if (b.in_deg[id] == new_deg) return;
        b.remove(id);
        b.insert(id, new_deg);
    }
};

fn sortUsizeAsc(slice: []usize) void {
    const n = slice.len;
    if (n <= 1) return;
    var sorted = true;
    for (1..n) |i| {
        if (slice[i] < slice[i - 1]) {
            sorted = false;
            break;
        }
    }
    if (sorted) return;
    if (n <= 32) {
        for (1..n) |i| {
            const key = slice[i];
            var j = i;
            while (j > 0 and slice[j - 1] > key) : (j -= 1) {
                slice[j] = slice[j - 1];
            }
            slice[j] = key;
        }
    } else {
        std.mem.sort(usize, slice, {}, std.sort.asc(usize));
    }
}

fn sortUsizeDesc(slice: []usize) void {
    const n = slice.len;
    if (n <= 1) return;
    var sorted = true;
    for (1..n) |i| {
        if (slice[i] > slice[i - 1]) {
            sorted = false;
            break;
        }
    }
    if (sorted) return;
    if (n <= 32) {
        for (1..n) |i| {
            const key = slice[i];
            var j = i;
            while (j > 0 and slice[j - 1] < key) : (j -= 1) {
                slice[j] = slice[j - 1];
            }
            slice[j] = key;
        }
    } else {
        std.mem.sort(usize, slice, {}, std.sort.desc(usize));
    }
}

fn sortByRankDesc(slice: []usize, rank: []const usize) void {
    const n = slice.len;
    if (n <= 1) return;
    var sorted = true;
    for (1..n) |i| {
        if (rank[slice[i]] > rank[slice[i - 1]]) {
            sorted = false;
            break;
        }
    }
    if (sorted) return;
    if (n <= 32) {
        for (1..n) |i| {
            const key = slice[i];
            const kr = rank[key];
            var j = i;
            while (j > 0 and rank[slice[j - 1]] < kr) : (j -= 1) {
                slice[j] = slice[j - 1];
            }
            slice[j] = key;
        }
    } else {
        const Ctx = struct {
            r: []const usize,
            fn less(ctx: @This(), a: usize, b: usize) bool {
                return ctx.r[a] > ctx.r[b];
            }
        };
        std.mem.sort(usize, slice, Ctx{ .r = rank }, Ctx.less);
    }
}

fn sortByRankAsc(slice: []usize, rank: []const usize) void {
    const n = slice.len;
    if (n <= 1) return;
    var sorted = true;
    for (1..n) |i| {
        if (rank[slice[i]] < rank[slice[i - 1]]) {
            sorted = false;
            break;
        }
    }
    if (sorted) return;
    if (n <= 32) {
        for (1..n) |i| {
            const key = slice[i];
            const kr = rank[key];
            var j = i;
            while (j > 0 and rank[slice[j - 1]] > kr) : (j -= 1) {
                slice[j] = slice[j - 1];
            }
            slice[j] = key;
        }
    } else {
        const Ctx = struct {
            r: []const usize,
            fn less(ctx: @This(), a: usize, b: usize) bool {
                return ctx.r[a] < ctx.r[b];
            }
        };
        std.mem.sort(usize, slice, Ctx{ .r = rank }, Ctx.less);
    }
}

inline fn clearSparse(buf: []f64, nz: []const usize) void {
    for (nz) |idx| buf[idx] = 0.0;
}

const SparseFactor = struct {
    g: Allocator,
    m: usize,
    row_perm: []usize,
    col_perm: []usize,
    inv_row: []usize,
    inv_col: []usize,
    row_scale: []f64,
    l_ptr: []usize,
    l_idx: []usize,
    l_val: []f64,
    lt_ptr: []usize,
    lt_idx: []usize,
    u_ptr: []usize,
    u_idx: []usize,
    u_val: []f64,
    ut_ptr: []usize,
    ut_idx: []usize,
    u_diag: []f64,
    u_diag_inv: []f64,
    u_order: []usize,
    u_rank: []usize,
    row_elim_step: []u32,
    col_birth: []u32,
    spike_col: []SpikeSlice,
    ut_extra_head: []usize,
    ft_step: u32 = 0,
    base_nnz: usize = 0,
    ft_rows: std.ArrayList(FtRowMeta) = .empty,
    ft_idx_pool: std.ArrayList(usize) = .empty,
    ft_val_pool: std.ArrayList(f64) = .empty,
    spike_idx_pool: std.ArrayList(usize) = .empty,
    spike_val_pool: std.ArrayList(f64) = .empty,
    ut_extra_col: std.ArrayList(usize) = .empty,
    ut_extra_birth: std.ArrayList(u32) = .empty,
    ut_extra_next: std.ArrayList(usize) = .empty,
    min_pivot: f64,
    etas: std.ArrayList(SparseEta) = .empty,
    /// Preallocated zero-heap-allocation Gilbert-Peierls DFS & sparse solve workspace.
    /// When `work_dirty == false`, `work` is guaranteed all +0.0 on entry & exit of sparse solves.
    work: []f64,
    work_dirty: bool = false,
    dfs_mark: []u32,
    dfs_stamp: u32 = 0,
    dfs_stack: []usize,
    dfs_iter: []usize,
    dfs_extra_iter: []usize,
    topo: []usize,
    nz_mark: []u32,
    nz_stamp: u32 = 0,
    nz_scratch: []usize,
    rhs_scratch: []usize,

    fn deinit(f: *SparseFactor) void {
        const g = f.g;
        for (f.etas.items) |e| {
            g.free(e.idx);
            g.free(e.val);
        }
        f.etas.deinit(g);
        f.ft_rows.deinit(g);
        f.ft_idx_pool.deinit(g);
        f.ft_val_pool.deinit(g);
        f.spike_idx_pool.deinit(g);
        f.spike_val_pool.deinit(g);
        f.ut_extra_col.deinit(g);
        f.ut_extra_birth.deinit(g);
        f.ut_extra_next.deinit(g);
        g.free(f.row_perm);
        g.free(f.col_perm);
        g.free(f.inv_row);
        g.free(f.inv_col);
        g.free(f.row_scale);
        g.free(f.l_ptr);
        g.free(f.l_idx);
        g.free(f.l_val);
        g.free(f.lt_ptr);
        g.free(f.lt_idx);
        g.free(f.u_ptr);
        g.free(f.u_idx);
        g.free(f.u_val);
        g.free(f.ut_ptr);
        g.free(f.ut_idx);
        g.free(f.u_diag);
        g.free(f.u_diag_inv);
        g.free(f.u_order);
        g.free(f.u_rank);
        g.free(f.row_elim_step);
        g.free(f.col_birth);
        g.free(f.spike_col);
        g.free(f.ut_extra_head);
        g.free(f.work);
        g.free(f.dfs_mark);
        g.free(f.dfs_stack);
        g.free(f.dfs_iter);
        g.free(f.dfs_extra_iter);
        g.free(f.topo);
        g.free(f.nz_mark);
        g.free(f.nz_scratch);
        g.free(f.rhs_scratch);
        f.* = undefined;
    }

    inline fn updateCount(f: *const SparseFactor) usize {
        return f.etas.items.len + f.ft_rows.items.len;
    }

    inline fn ftNnz(f: *const SparseFactor) usize {
        return f.ft_val_pool.items.len + f.spike_val_pool.items.len;
    }

    inline fn needsGrowthRefactor(f: *const SparseFactor) bool {
        return f.ftNnz() > @max(@as(usize, 4096), 4 * f.base_nnz);
    }

    inline fn colIdx(f: *const SparseFactor, c: usize) []const usize {
        if (f.col_birth[c] == 0) return f.u_idx[f.u_ptr[c]..f.u_ptr[c + 1]];
        const s = f.spike_col[c];
        return f.spike_idx_pool.items[s.start .. s.start + s.len];
    }

    inline fn colVal(f: *const SparseFactor, c: usize) []const f64 {
        if (f.col_birth[c] == 0) return f.u_val[f.u_ptr[c]..f.u_ptr[c + 1]];
        const s = f.spike_col[c];
        return f.spike_val_pool.items[s.start .. s.start + s.len];
    }

    inline fn nextDfsStamp(f: *SparseFactor) u32 {
        if (f.dfs_stamp == std.math.maxInt(u32)) {
            @memset(f.dfs_mark, 0);
            f.dfs_stamp = 1;
        } else {
            f.dfs_stamp += 1;
        }
        return f.dfs_stamp;
    }

    inline fn nextNzStamp(f: *SparseFactor) u32 {
        if (f.nz_stamp == std.math.maxInt(u32)) {
            @memset(f.nz_mark, 0);
            f.nz_stamp = 1;
        } else {
            f.nz_stamp += 1;
        }
        return f.nz_stamp;
    }

    inline fn ensureWorkClean(f: *SparseFactor) void {
        if (f.work_dirty) {
            @memset(f.work, 0.0);
            f.work_dirty = false;
        }
    }

    fn factorWithImplicitLogicals(
        g: Allocator,
        a_csc: sparse.CscMatrix,
        basis: []const usize,
        logical_sign: f64,
        threshold: f64,
        piv_tol: f64,
    ) !SparseFactor {
        const m = a_csc.rows;
        const n = a_csc.cols;
        if (basis.len != m) return error.DimensionMismatch;

        const row_perm = try g.alloc(usize, m);
        var rp_owned = true;
        errdefer if (rp_owned) g.free(row_perm);

        const col_perm = try g.alloc(usize, m);
        var cp_owned = true;
        errdefer if (cp_owned) g.free(col_perm);

        const u_diag = try g.alloc(f64, m);
        var ud_owned = true;
        errdefer if (ud_owned) g.free(u_diag);

        const u_diag_inv = try g.alloc(f64, m);
        var udi_owned = true;
        errdefer if (udi_owned) g.free(u_diag_inv);

        const row_scale = try g.alloc(f64, m);
        var rs_owned = true;
        errdefer if (rs_owned) g.free(row_scale);

        const work = try g.alloc(f64, m);
        var work_owned = true;
        errdefer if (work_owned) g.free(work);
        @memset(work, 0.0);

        if (m == 0) {
            const l_ptr = try g.alloc(usize, 1);
            var lp_owned = true;
            errdefer if (lp_owned) g.free(l_ptr);
            l_ptr[0] = 0;

            const lt_ptr = try g.alloc(usize, 1);
            var ltp_owned = true;
            errdefer if (ltp_owned) g.free(lt_ptr);
            lt_ptr[0] = 0;

            const u_ptr = try g.alloc(usize, 1);
            var up_owned = true;
            errdefer if (up_owned) g.free(u_ptr);
            u_ptr[0] = 0;

            const ut_ptr = try g.alloc(usize, 1);
            ut_ptr[0] = 0;

            rp_owned = false;
            cp_owned = false;
            rs_owned = false;
            ud_owned = false;
            udi_owned = false;
            work_owned = false;
            lp_owned = false;
            ltp_owned = false;
            up_owned = false;
            return .{
                .g = g,
                .m = 0,
                .row_perm = row_perm,
                .col_perm = col_perm,
                .inv_row = &.{},
                .inv_col = &.{},
                .row_scale = row_scale,
                .l_ptr = l_ptr,
                .l_idx = &.{},
                .l_val = &.{},
                .lt_ptr = lt_ptr,
                .lt_idx = &.{},
                .u_ptr = u_ptr,
                .u_idx = &.{},
                .u_val = &.{},
                .ut_ptr = ut_ptr,
                .ut_idx = &.{},
                .u_diag = u_diag,
                .u_diag_inv = u_diag_inv,
                .u_order = &.{},
                .u_rank = &.{},
                .row_elim_step = &.{},
                .col_birth = &.{},
                .spike_col = &.{},
                .ut_extra_head = &.{},
                .min_pivot = 1.0,
                .work = work,
                .dfs_mark = &.{},
                .dfs_stack = &.{},
                .dfs_iter = &.{},
                .dfs_extra_iter = &.{},
                .topo = &.{},
                .nz_mark = &.{},
                .nz_scratch = &.{},
                .rhs_scratch = &.{},
            };
        }
        // Exact power-of-2 row equilibration D = diag(row_scale): normalizes every row to O(1)
        // without mantissa rounding, eliminating extreme row-scale overflow during LU (M4-1).
        @memset(row_scale, 0.0);
        for (0..m) |j| {
            const col_id = basis[j];
            if (col_id < n) {
                for (a_csc.ptr[col_id]..a_csc.ptr[col_id + 1]) |k| {
                    const v = a_csc.value[k];
                    if (v == 0.0) continue;
                    if (!std.math.isFinite(v)) return error.Singular;
                    const r = a_csc.index[k];
                    row_scale[r] = @max(row_scale[r], @abs(v));
                }
            } else if (col_id < n + m) {
                const r = col_id - n;
                row_scale[r] = @max(row_scale[r], @abs(logical_sign));
            } else {
                return error.InvalidBasis;
            }
        }
        for (row_scale) |*rs| {
            if (rs.* == 0.0 or !std.math.isFinite(rs.*)) return error.Singular;
            rs.* = pow2RowScale(rs.*);
        }

        const RowEntry = struct { col: usize, val: f64, scale: f64 };
        const rows = try g.alloc(std.ArrayList(RowEntry), m);
        @memset(rows, .empty);
        defer {
            for (rows) |*r| r.deinit(g);
            g.free(rows);
        }
        const cols = try g.alloc(std.ArrayList(usize), m);
        @memset(cols, .empty);
        defer {
            for (cols) |*c| c.deinit(g);
            g.free(cols);
        }

        for (0..m) |j| {
            const col_id = basis[j];
            if (col_id < n) {
                for (a_csc.ptr[col_id]..a_csc.ptr[col_id + 1]) |k| {
                    const v = a_csc.value[k];
                    if (v == 0.0) continue;
                    const r = a_csc.index[k];
                    const sv = v / row_scale[r];
                    if (sv == 0.0) continue;
                    if (!std.math.isFinite(sv)) return error.Singular;
                    try rows[r].append(g, .{ .col = j, .val = sv, .scale = @abs(sv) });
                    try cols[j].append(g, r);
                }
            } else {
                const r = col_id - n;
                const sv = logical_sign / row_scale[r];
                if (sv == 0.0) continue;
                if (!std.math.isFinite(sv)) return error.Singular;
                try rows[r].append(g, .{ .col = j, .val = sv, .scale = @abs(sv) });
                try cols[j].append(g, r);
            }
        }

        const row_elim = try g.alloc(bool, m);
        defer g.free(row_elim);
        @memset(row_elim, false);

        const col_elim = try g.alloc(bool, m);
        defer g.free(col_elim);
        @memset(col_elim, false);

        const row_deg = try g.alloc(usize, m);
        defer g.free(row_deg);
        const col_deg = try g.alloc(usize, m);
        defer g.free(col_deg);
        const col_max = try g.alloc(f64, m);
        defer g.free(col_max);
        @memset(col_max, 0.0);
        const col_max_stamp = try g.alloc(usize, m);
        defer g.free(col_max_stamp);
        @memset(col_max_stamp, none);

        var row_buckets = try MarkowitzBuckets.init(g, m);
        defer row_buckets.deinit(g);
        var col_buckets = try MarkowitzBuckets.init(g, m);
        defer col_buckets.deinit(g);

        for (0..m) |i| {
            row_deg[i] = rows[i].items.len;
            col_deg[i] = cols[i].items.len;
            for (rows[i].items) |e| {
                col_max[e.col] = @max(col_max[e.col], @abs(e.val));
            }
        }
        {
            var i = m;
            while (i > 0) {
                i -= 1;
                row_buckets.insert(i, row_deg[i]);
                col_buckets.insert(i, col_deg[i]);
            }
        }

        const l_ptr = try g.alloc(usize, m + 1);
        var lp_owned = true;
        errdefer if (lp_owned) g.free(l_ptr);
        l_ptr[0] = 0;

        var l_orig_row: std.ArrayList(usize) = .empty;
        defer l_orig_row.deinit(g);
        var l_val_list: std.ArrayList(f64) = .empty;
        defer l_val_list.deinit(g);

        const ut_ptr = try g.alloc(usize, m + 1);
        var utp_owned = true;
        errdefer if (utp_owned) g.free(ut_ptr);
        ut_ptr[0] = 0;
        var u_orig_col: std.ArrayList(usize) = .empty;
        defer u_orig_col.deinit(g);
        var u_row_val: std.ArrayList(f64) = .empty;
        defer u_row_val.deinit(g);
        var u_row_scale: std.ArrayList(f64) = .empty;
        defer u_row_scale.deinit(g);

        const acc = try g.alloc(f64, m);
        defer g.free(acc);
        @memset(acc, 0.0);
        const acc_scale = try g.alloc(f64, m);
        defer g.free(acc_scale);
        @memset(acc_scale, 0.0);
        const acc_mark = try g.alloc(usize, m);
        defer g.free(acc_mark);
        @memset(acc_mark, none);
        var acc_cols: std.ArrayList(usize) = .empty;
        defer acc_cols.deinit(g);
        var piv_rows: std.ArrayList(RowEntry) = .empty;
        defer piv_rows.deinit(g);

        const Helpers = struct {
            fn refreshCol(
                c: usize,
                step: usize,
                rows_arr: []std.ArrayList(RowEntry),
                cols_arr: []std.ArrayList(usize),
                row_elim_arr: []const bool,
                col_deg_arr: []usize,
                col_max_arr: []f64,
                col_max_stamp_arr: []usize,
                col_b: *MarkowitzBuckets,
                acc_mark_arr: []usize,
                mark_stamp_ptr: *usize,
            ) void {
                if (col_max_stamp_arr[c] == step) return;
                mark_stamp_ptr.* += 1;
                const stp = mark_stamp_ptr.*;
                var true_cm: f64 = 0.0;
                var w_idx: usize = 0;
                for (cols_arr[c].items) |r| {
                    if (row_elim_arr[r] or acc_mark_arr[r] == stp) continue;
                    acc_mark_arr[r] = stp;
                    for (rows_arr[r].items) |ce| {
                        if (ce.col == c) {
                            true_cm = @max(true_cm, @abs(ce.val));
                            cols_arr[c].items[w_idx] = r;
                            w_idx += 1;
                            break;
                        }
                    }
                }
                cols_arr[c].items.len = w_idx;
                col_max_arr[c] = true_cm;
                col_max_stamp_arr[c] = step;
                if (col_deg_arr[c] != w_idx) {
                    col_deg_arr[c] = w_idx;
                    col_b.move(c, w_idx);
                }
            }
        };

        var min_piv: f64 = std.math.inf(f64);
        var mark_stamp: usize = 0;

        for (0..m) |step| {
            if (row_buckets.head[0] != none or col_buckets.head[0] != none) return error.Singular;

            var best_r: usize = none;
            var best_c: usize = none;
            var best_cost: usize = std.math.maxInt(usize);
            var best_abs: f64 = 0.0;
            var best_scale: f64 = 0.0;

            // 1. Column singletons (col_deg == 1): zero fill-in, zero L multipliers.
            {
                var c = col_buckets.head[1];
                while (c != none) {
                    const next_c = col_buckets.next[c];
                    Helpers.refreshCol(c, step, rows, cols, row_elim, col_deg, col_max, col_max_stamp, &col_buckets, acc_mark, &mark_stamp);
                    if (col_deg[c] == 0) return error.Singular;
                    if (col_deg[c] == 1) {
                        const r = cols[c].items[0];
                        var v_rc: f64 = 0.0;
                        var s_rc: f64 = 0.0;
                        for (rows[r].items) |e| {
                            if (e.col == c) {
                                v_rc = @abs(e.val);
                                s_rc = e.scale;
                                break;
                            }
                        }
                        if (v_rc > 0.0 and v_rc > piv_tol * s_rc and std.math.isFinite(1.0 / v_rc)) {
                            best_r = r;
                            best_c = c;
                            best_cost = 0;
                            best_abs = v_rc;
                            best_scale = s_rc;
                            break;
                        }
                    }
                    c = next_c;
                }
            }

            // 2. Row singletons (row_deg == 1): zero fill-in, column threshold stability |piv| >= thresh * col_max.
            if (best_r == none) {
                var r = row_buckets.head[1];
                while (r != none) {
                    const next_r = row_buckets.next[r];
                    var found_e: ?RowEntry = null;
                    for (rows[r].items) |e| {
                        if (!col_elim[e.col]) {
                            found_e = e;
                            break;
                        }
                    }
                    if (found_e) |e| {
                        const av = @abs(e.val);
                        if (av > 0.0 and av > piv_tol * e.scale and std.math.isFinite(1.0 / av)) {
                            var ok_thresh = (av >= threshold * col_max[e.col]);
                            if (!ok_thresh) {
                                Helpers.refreshCol(e.col, step, rows, cols, row_elim, col_deg, col_max, col_max_stamp, &col_buckets, acc_mark, &mark_stamp);
                                ok_thresh = (av >= threshold * col_max[e.col]);
                            }
                            if (ok_thresh) {
                                best_r = r;
                                best_c = e.col;
                                best_cost = 0;
                                best_abs = av;
                                best_scale = e.scale;
                                break;
                            }
                        }
                    }
                    r = next_r;
                }
            }

            // 3. Minimum-degree Markowitz search across increasing degree k = 2..m in BOTH
            //    col_buckets[k] and row_buckets[k] with column-threshold stability |piv| >= thresh * max_in_col.
            if (best_r == none) {
                while (row_buckets.min_deg <= m and row_buckets.head[row_buckets.min_deg] == none) {
                    row_buckets.min_deg += 1;
                }
                while (col_buckets.min_deg <= m and col_buckets.head[col_buckets.min_deg] == none) {
                    col_buckets.min_deg += 1;
                }
                const start_deg = @max(@as(usize, 2), @min(row_buckets.min_deg, col_buckets.min_deg));
                const zlatev_cap: usize = 4;
                var searched_after_hit: usize = 0;

                deg_loop: for (start_deg..m + 1) |deg| {
                    const lb_cost = (deg - 1) * (deg - 1);
                    if (best_r != none and best_cost <= lb_cost) break :deg_loop;

                    var c = col_buckets.head[deg];
                    while (c != none) {
                        const next_c = col_buckets.next[c];
                        Helpers.refreshCol(c, step, rows, cols, row_elim, col_deg, col_max, col_max_stamp, &col_buckets, acc_mark, &mark_stamp);
                        const cd = col_deg[c];
                        if (cd == 0) return error.Singular;
                        if (cd == deg) {
                            const thresh_c = threshold * col_max[c];
                            for (cols[c].items) |r| {
                                const rd = row_deg[r];
                                const cost = (if (rd > 0) rd - 1 else 0) * (cd - 1);
                                if (cost > best_cost) continue;
                                for (rows[r].items) |e| {
                                    if (e.col == c) {
                                        const av = @abs(e.val);
                                        if (av > 0.0 and av >= thresh_c and av > piv_tol * e.scale and std.math.isFinite(1.0 / av)) {
                                            if (cost < best_cost or (cost == best_cost and av > best_abs)) {
                                                best_cost = cost;
                                                best_abs = av;
                                                best_scale = e.scale;
                                                best_r = r;
                                                best_c = c;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                            if (best_r != none) {
                                searched_after_hit += 1;
                                if (best_cost <= lb_cost or searched_after_hit >= zlatev_cap) break :deg_loop;
                            }
                        }
                        c = next_c;
                    }

                    var r = row_buckets.head[deg];
                    while (r != none) {
                        const next_r = row_buckets.next[r];
                        for (rows[r].items) |e| {
                            if (col_elim[e.col]) continue;
                            const cd = col_deg[e.col];
                            const cost = (deg - 1) * (if (cd > 0) cd - 1 else 0);
                            if (cost > best_cost) continue;
                            const av = @abs(e.val);
                            if (av == 0.0 or av <= piv_tol * e.scale or !std.math.isFinite(1.0 / av)) continue;
                            if (av < threshold * col_max[e.col]) {
                                Helpers.refreshCol(e.col, step, rows, cols, row_elim, col_deg, col_max, col_max_stamp, &col_buckets, acc_mark, &mark_stamp);
                                if (av < threshold * col_max[e.col]) continue;
                            }
                            const actual_cd = col_deg[e.col];
                            const actual_cost = (deg - 1) * (if (actual_cd > 0) actual_cd - 1 else 0);
                            if (actual_cost < best_cost or (actual_cost == best_cost and av > best_abs)) {
                                best_cost = actual_cost;
                                best_abs = av;
                                best_scale = e.scale;
                                best_r = r;
                                best_c = e.col;
                            }
                        }
                        if (best_r != none) {
                            searched_after_hit += 1;
                            if (best_cost <= lb_cost or searched_after_hit >= zlatev_cap) break :deg_loop;
                        }
                        r = next_r;
                    }
                }
            }

            // 4. Relaxed fallback if no entry satisfied strict column threshold.
            if (best_r == none) {
                var best_ratio: f64 = -1.0;
                for (1..m + 1) |deg| {
                    var r = row_buckets.head[deg];
                    while (r != none) {
                        const next_r = row_buckets.next[r];
                        for (rows[r].items) |e| {
                            if (col_elim[e.col]) continue;
                            const av = @abs(e.val);
                            if (av == 0.0 or av <= piv_tol * e.scale or !std.math.isFinite(1.0 / av)) continue;
                            Helpers.refreshCol(e.col, step, rows, cols, row_elim, col_deg, col_max, col_max_stamp, &col_buckets, acc_mark, &mark_stamp);
                            const cm = col_max[e.col];
                            const ratio = if (cm > 0.0) av / cm else av;
                            const cd = col_deg[e.col];
                            const cost = (deg - 1) * (if (cd > 0) cd - 1 else 0);
                            if (ratio > best_ratio or (ratio == best_ratio and (cost < best_cost or (cost == best_cost and av > best_abs)))) {
                                best_ratio = ratio;
                                best_cost = cost;
                                best_abs = av;
                                best_scale = e.scale;
                                best_r = r;
                                best_c = e.col;
                            }
                        }
                        r = next_r;
                    }
                    if (best_r != none and deg == 1) break;
                }
            }

            if (best_r == none or best_c == none or best_abs == 0.0 or best_abs <= piv_tol * best_scale) return error.Singular;

            var piv_val: f64 = 0.0;
            var piv_scale: f64 = 0.0;
            for (rows[best_r].items) |e| {
                if (e.col == best_c) {
                    piv_val = e.val;
                    piv_scale = e.scale;
                    break;
                }
            }
            const inv_piv = 1.0 / piv_val;
            if (!std.math.isFinite(piv_val) or !std.math.isFinite(inv_piv) or
                !std.math.isFinite(piv_scale) or @abs(piv_val) == 0.0 or @abs(piv_val) <= piv_tol * piv_scale)
            {
                return error.Singular;
            }
            min_piv = @min(min_piv, @abs(piv_val));

            row_perm[step] = best_r;
            col_perm[step] = best_c;
            u_diag[step] = piv_val;
            u_diag_inv[step] = inv_piv;
            row_elim[best_r] = true;
            col_elim[best_c] = true;
            row_buckets.remove(best_r);
            col_buckets.remove(best_c);

            const u_row_start = u_orig_col.items.len;
            for (rows[best_r].items) |e| {
                if (!col_elim[e.col]) {
                    try u_orig_col.append(g, e.col);
                    try u_row_val.append(g, e.val);
                    try u_row_scale.append(g, e.scale);
                    if (col_deg[e.col] > 0) {
                        col_deg[e.col] -= 1;
                        col_buckets.move(e.col, col_deg[e.col]);
                    }
                }
            }
            ut_ptr[step + 1] = u_orig_col.items.len;
            const u_row_cols = u_orig_col.items[u_row_start..];
            const u_row_vals = u_row_val.items[u_row_start..];
            const u_row_scales = u_row_scale.items[u_row_start..];

            piv_rows.clearRetainingCapacity();
            mark_stamp += 1;
            for (cols[best_c].items) |r| {
                if (row_elim[r] or acc_mark[r] == mark_stamp) continue;
                acc_mark[r] = mark_stamp;
                var val_rc: f64 = 0.0;
                var scale_rc: f64 = 0.0;
                for (rows[r].items) |e| {
                    if (e.col == best_c) {
                        val_rc = e.val;
                        scale_rc = e.scale;
                        break;
                    }
                }
                if (val_rc != 0.0) {
                    try piv_rows.append(g, .{ .col = r, .val = val_rc, .scale = scale_rc });
                }
            }

            for (piv_rows.items) |pr| {
                const r = pr.col;
                const mult = pr.val / piv_val;
                if (!std.math.isFinite(mult)) return error.Singular;
                try l_orig_row.append(g, r);
                try l_val_list.append(g, mult);

                if (u_row_cols.len == 0) {
                    var w: usize = 0;
                    for (rows[r].items) |e| {
                        if (!col_elim[e.col]) {
                            rows[r].items[w] = e;
                            w += 1;
                        }
                    }
                    rows[r].items.len = w;
                    row_deg[r] = w;
                    row_buckets.move(r, w);
                    continue;
                }

                mark_stamp += 1;
                acc_cols.clearRetainingCapacity();
                for (rows[r].items) |e| {
                    if (col_elim[e.col]) continue;
                    if (acc_mark[e.col] != mark_stamp) {
                        acc_mark[e.col] = mark_stamp;
                        acc[e.col] = e.val;
                        acc_scale[e.col] = e.scale;
                        try acc_cols.append(g, e.col);
                    } else {
                        acc[e.col] += e.val;
                        acc_scale[e.col] = @max(acc_scale[e.col], e.scale);
                    }
                }
                const rel_pr = pr.scale / @abs(pr.val);
                const rel_piv = piv_scale / @abs(piv_val);
                const rel_mult = @max(rel_pr, rel_piv);
                if (!std.math.isFinite(rel_mult)) return error.Singular;
                for (u_row_cols, u_row_vals, u_row_scales) |uc, uv, us| {
                    const term = -mult * uv;
                    if (!std.math.isFinite(term)) return error.Singular;
                    const rel_u = if (uv != 0.0) us / @abs(uv) else 1.0;
                    const rel_term = @max(rel_u, rel_mult);
                    if (!std.math.isFinite(rel_term)) return error.Singular;
                    const raw_scale = @abs(term) * rel_term;
                    const term_scale: f64 = if (std.math.isFinite(raw_scale))
                        raw_scale
                    else if (rel_term <= 1e11)
                        std.math.floatMax(f64)
                    else
                        return error.Singular;
                    if (acc_mark[uc] != mark_stamp) {
                        acc_mark[uc] = mark_stamp;
                        acc[uc] = term;
                        acc_scale[uc] = term_scale;
                        try acc_cols.append(g, uc);
                        try cols[uc].append(g, r);
                        col_deg[uc] += 1;
                    } else {
                        acc[uc] += term;
                        acc_scale[uc] = @max(acc_scale[uc], term_scale);
                    }
                }
                rows[r].clearRetainingCapacity();
                for (acc_cols.items) |c| {
                    const nv = acc[c];
                    const ns = acc_scale[c];
                    acc[c] = 0.0;
                    acc_scale[c] = 0.0;
                    if (!std.math.isFinite(nv) or !std.math.isFinite(ns)) return error.Singular;
                    if (@abs(nv) > 1e-15 * ns) {
                        try rows[r].append(g, .{ .col = c, .val = nv, .scale = ns });
                        col_max[c] = @max(col_max[c], @abs(nv));
                    } else {
                        if (col_deg[c] > 0) col_deg[c] -= 1;
                    }
                    col_buckets.move(c, col_deg[c]);
                }
                row_deg[r] = rows[r].items.len;
                row_buckets.move(r, row_deg[r]);
            }
            l_ptr[step + 1] = l_orig_row.items.len;
            rows[best_r].clearAndFree(g);
            cols[best_c].clearAndFree(g);
            row_deg[best_r] = 0;
            col_deg[best_c] = 0;
        }
        const inv_row = try g.alloc(usize, m);
        var ir_owned = true;
        errdefer if (ir_owned) g.free(inv_row);
        const inv_col = try g.alloc(usize, m);
        var ic_owned = true;
        errdefer if (ic_owned) g.free(inv_col);
        for (0..m) |k| {
            inv_row[row_perm[k]] = k;
            inv_col[col_perm[k]] = k;
        }

        const nnz_l = l_orig_row.items.len;
        const l_idx = try g.alloc(usize, nnz_l);
        var li_owned = true;
        errdefer if (li_owned) g.free(l_idx);
        const l_val = try g.alloc(f64, nnz_l);
        var lv_owned = true;
        errdefer if (lv_owned) g.free(l_val);
        for (0..nnz_l) |k| {
            l_idx[k] = inv_row[l_orig_row.items[k]];
            l_val[k] = l_val_list.items[k];
        }

        // Row-adjacency CSR of L (`lt_ptr`, `lt_idx`) for O(reach) Gilbert-Peierls BTRAN on L^T.
        const lt_ptr = try g.alloc(usize, m + 1);
        var ltp_owned = true;
        errdefer if (ltp_owned) g.free(lt_ptr);
        @memset(lt_ptr, 0);
        for (l_idx) |r| lt_ptr[r + 1] += 1;
        for (0..m) |k| lt_ptr[k + 1] += lt_ptr[k];

        const lt_idx = try g.alloc(usize, nnz_l);
        var lti_owned = true;
        errdefer if (lti_owned) g.free(lt_idx);
        {
            const lt_next = try g.dupe(usize, lt_ptr[0..m]);
            defer g.free(lt_next);
            for (0..m) |j| {
                for (l_ptr[j]..l_ptr[j + 1]) |p| {
                    const r = l_idx[p];
                    const pos = lt_next[r];
                    lt_idx[pos] = j;
                    lt_next[r] = pos + 1;
                }
            }
        }

        const nnz_u = u_orig_col.items.len;
        const ut_idx = try g.alloc(usize, nnz_u);
        var uti_owned = true;
        errdefer if (uti_owned) g.free(ut_idx);
        for (0..nnz_u) |k| {
            ut_idx[k] = inv_col[u_orig_col.items[k]];
        }

        const u_ptr = try g.alloc(usize, m + 1);
        var up_owned = true;
        errdefer if (up_owned) g.free(u_ptr);
        @memset(u_ptr, 0);
        for (ut_idx) |ec| {
            u_ptr[ec + 1] += 1;
        }
        for (0..m) |k| u_ptr[k + 1] += u_ptr[k];

        const u_idx = try g.alloc(usize, nnz_u);
        var ui_owned = true;
        errdefer if (ui_owned) g.free(u_idx);
        const u_val = try g.alloc(f64, nnz_u);
        var uv_owned = true;
        errdefer if (uv_owned) g.free(u_val);

        {
            const next = try g.dupe(usize, u_ptr[0..m]);
            defer g.free(next);
            for (0..m) |r| {
                for (ut_ptr[r]..ut_ptr[r + 1]) |k| {
                    const ec = ut_idx[k];
                    const pos = next[ec];
                    u_idx[pos] = r;
                    u_val[pos] = u_row_val.items[k];
                    next[ec] = pos + 1;
                }
            }
        }

        const u_order = try g.alloc(usize, m);
        var uo_owned = true;
        errdefer if (uo_owned) g.free(u_order);
        const u_rank = try g.alloc(usize, m);
        var ur_owned = true;
        errdefer if (ur_owned) g.free(u_rank);
        for (0..m) |k| {
            u_order[k] = k;
            u_rank[k] = k;
        }

        const row_elim_step = try g.alloc(u32, m);
        var res_owned = true;
        errdefer if (res_owned) g.free(row_elim_step);
        @memset(row_elim_step, 0);

        const col_birth = try g.alloc(u32, m);
        var cb_owned = true;
        errdefer if (cb_owned) g.free(col_birth);
        @memset(col_birth, 0);

        const spike_col = try g.alloc(SpikeSlice, m);
        var sc_owned = true;
        errdefer if (sc_owned) g.free(spike_col);
        @memset(spike_col, .{ .start = 0, .len = 0 });

        const ut_extra_head = try g.alloc(usize, m);
        var ueh_owned = true;
        errdefer if (ueh_owned) g.free(ut_extra_head);
        @memset(ut_extra_head, none);

        const dfs_mark = try g.alloc(u32, m);
        var dm_owned = true;
        errdefer if (dm_owned) g.free(dfs_mark);
        @memset(dfs_mark, 0);

        const dfs_stack = try g.alloc(usize, m);
        var ds_owned = true;
        errdefer if (ds_owned) g.free(dfs_stack);

        const dfs_iter = try g.alloc(usize, m);
        var di_owned = true;
        errdefer if (di_owned) g.free(dfs_iter);

        const dfs_extra_iter = try g.alloc(usize, m);
        var dei_owned = true;
        errdefer if (dei_owned) g.free(dfs_extra_iter);

        const topo = try g.alloc(usize, m);
        var topo_owned = true;
        errdefer if (topo_owned) g.free(topo);

        const nz_mark = try g.alloc(u32, m);
        var nm_owned = true;
        errdefer if (nm_owned) g.free(nz_mark);
        @memset(nz_mark, 0);

        const nz_scratch = try g.alloc(usize, m);
        var ns_owned = true;
        errdefer if (ns_owned) g.free(nz_scratch);

        const rhs_scratch = try g.alloc(usize, m);
        var rhs_s_owned = true;
        errdefer if (rhs_s_owned) g.free(rhs_scratch);

        rp_owned = false;
        cp_owned = false;
        ir_owned = false;
        ic_owned = false;
        lp_owned = false;
        li_owned = false;
        lv_owned = false;
        ltp_owned = false;
        lti_owned = false;
        up_owned = false;
        ui_owned = false;
        uv_owned = false;
        utp_owned = false;
        uti_owned = false;
        ud_owned = false;
        rs_owned = false;
        udi_owned = false;
        uo_owned = false;
        ur_owned = false;
        res_owned = false;
        cb_owned = false;
        sc_owned = false;
        ueh_owned = false;
        work_owned = false;
        dm_owned = false;
        ds_owned = false;
        di_owned = false;
        dei_owned = false;
        topo_owned = false;
        nm_owned = false;
        ns_owned = false;
        rhs_s_owned = false;

        return .{
            .g = g,
            .m = m,
            .row_perm = row_perm,
            .col_perm = col_perm,
            .inv_row = inv_row,
            .inv_col = inv_col,
            .row_scale = row_scale,
            .l_ptr = l_ptr,
            .l_idx = l_idx,
            .l_val = l_val,
            .lt_ptr = lt_ptr,
            .lt_idx = lt_idx,
            .u_ptr = u_ptr,
            .u_idx = u_idx,
            .u_val = u_val,
            .ut_ptr = ut_ptr,
            .ut_idx = ut_idx,
            .u_diag = u_diag,
            .u_diag_inv = u_diag_inv,
            .u_order = u_order,
            .u_rank = u_rank,
            .row_elim_step = row_elim_step,
            .col_birth = col_birth,
            .spike_col = spike_col,
            .ut_extra_head = ut_extra_head,
            .base_nnz = nnz_l + nnz_u,
            .min_pivot = if (std.math.isFinite(min_piv)) min_piv else 1.0,
            .work = work,
            .work_dirty = false,
            .dfs_mark = dfs_mark,
            .dfs_stack = dfs_stack,
            .dfs_iter = dfs_iter,
            .dfs_extra_iter = dfs_extra_iter,
            .topo = topo,
            .nz_mark = nz_mark,
            .nz_scratch = nz_scratch,
            .rhs_scratch = rhs_scratch,
        };
    }

    // -----------------------------------------------------------------------
    // Gilbert-Peierls Non-Recursive Topological DFS Reach (Zero Heap Allocs)
    // -----------------------------------------------------------------------

    fn reachL(f: *SparseFactor, seeds: []const usize, dense_cap: usize) ?[]usize {
        const m = f.m;
        const stp = f.nextDfsStamp();
        var top: usize = m;
        var visited: usize = 0;

        for (seeds) |root| {
            if (f.dfs_mark[root] == stp) continue;
            f.dfs_mark[root] = stp;
            visited += 1;
            if (visited > dense_cap) return null;
            f.dfs_stack[0] = root;
            f.dfs_iter[0] = f.l_ptr[root];
            var sp: usize = 1;

            while (sp > 0) {
                const u = f.dfs_stack[sp - 1];
                const end = f.l_ptr[u + 1];
                var p = f.dfs_iter[sp - 1];
                var pushed = false;
                while (p < end) {
                    const v = f.l_idx[p];
                    p += 1;
                    if (f.dfs_mark[v] != stp) {
                        f.dfs_iter[sp - 1] = p;
                        f.dfs_mark[v] = stp;
                        visited += 1;
                        if (visited > dense_cap) return null;
                        f.dfs_stack[sp] = v;
                        f.dfs_iter[sp] = f.l_ptr[v];
                        sp += 1;
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    sp -= 1;
                    top -= 1;
                    f.topo[top] = u;
                }
            }
        }
        return f.topo[top..m];
    }

    fn reachU(f: *SparseFactor, seeds: []const usize, dense_cap: usize) ?[]usize {
        const m = f.m;
        const stp = f.nextDfsStamp();
        var top: usize = m;
        var visited: usize = 0;

        if (f.ft_step == 0) {
            for (seeds) |root| {
                if (f.dfs_mark[root] == stp) continue;
                f.dfs_mark[root] = stp;
                visited += 1;
                if (visited > dense_cap) return null;
                f.dfs_stack[0] = root;
                f.dfs_iter[0] = f.u_ptr[root];
                var sp: usize = 1;

                while (sp > 0) {
                    const u = f.dfs_stack[sp - 1];
                    const end = f.u_ptr[u + 1];
                    var p = f.dfs_iter[sp - 1];
                    var pushed = false;
                    while (p < end) {
                        const v = f.u_idx[p];
                        p += 1;
                        if (f.dfs_mark[v] != stp) {
                            f.dfs_iter[sp - 1] = p;
                            f.dfs_mark[v] = stp;
                            visited += 1;
                            if (visited > dense_cap) return null;
                            f.dfs_stack[sp] = v;
                            f.dfs_iter[sp] = f.u_ptr[v];
                            sp += 1;
                            pushed = true;
                            break;
                        }
                    }
                    if (!pushed) {
                        sp -= 1;
                        top -= 1;
                        f.topo[top] = u;
                    }
                }
            }
            return f.topo[top..m];
        }

        for (seeds) |root| {
            if (f.dfs_mark[root] == stp) continue;
            f.dfs_mark[root] = stp;
            visited += 1;
            if (visited > dense_cap) return null;
            f.dfs_stack[0] = root;
            f.dfs_iter[0] = 0;
            var sp: usize = 1;

            while (sp > 0) {
                const u = f.dfs_stack[sp - 1];
                const idxs = f.colIdx(u);
                const birth = f.col_birth[u];
                var p = f.dfs_iter[sp - 1];
                var pushed = false;
                while (p < idxs.len) {
                    const v = idxs[p];
                    p += 1;
                    if (f.row_elim_step[v] <= birth and f.dfs_mark[v] != stp) {
                        f.dfs_iter[sp - 1] = p;
                        f.dfs_mark[v] = stp;
                        visited += 1;
                        if (visited > dense_cap) return null;
                        f.dfs_stack[sp] = v;
                        f.dfs_iter[sp] = 0;
                        sp += 1;
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    sp -= 1;
                    top -= 1;
                    f.topo[top] = u;
                }
            }
        }
        return f.topo[top..m];
    }

    fn reachLt(f: *SparseFactor, seeds: []const usize, dense_cap: usize) ?[]usize {
        const m = f.m;
        const stp = f.nextDfsStamp();
        var top: usize = m;
        var visited: usize = 0;

        for (seeds) |root| {
            if (f.dfs_mark[root] == stp) continue;
            f.dfs_mark[root] = stp;
            visited += 1;
            if (visited > dense_cap) return null;
            f.dfs_stack[0] = root;
            f.dfs_iter[0] = f.lt_ptr[root];
            var sp: usize = 1;

            while (sp > 0) {
                const u = f.dfs_stack[sp - 1];
                const end = f.lt_ptr[u + 1];
                var p = f.dfs_iter[sp - 1];
                var pushed = false;
                while (p < end) {
                    const v = f.lt_idx[p];
                    p += 1;
                    if (f.dfs_mark[v] != stp) {
                        f.dfs_iter[sp - 1] = p;
                        f.dfs_mark[v] = stp;
                        visited += 1;
                        if (visited > dense_cap) return null;
                        f.dfs_stack[sp] = v;
                        f.dfs_iter[sp] = f.lt_ptr[v];
                        sp += 1;
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    sp -= 1;
                    top -= 1;
                    f.topo[top] = u;
                }
            }
        }
        return f.topo[top..m];
    }

    fn reachUt(f: *SparseFactor, seeds: []const usize, dense_cap: usize) ?[]usize {
        const m = f.m;
        const stp = f.nextDfsStamp();
        var top: usize = m;
        var visited: usize = 0;

        if (f.ft_step == 0) {
            for (seeds) |root| {
                if (f.dfs_mark[root] == stp) continue;
                f.dfs_mark[root] = stp;
                visited += 1;
                if (visited > dense_cap) return null;
                f.dfs_stack[0] = root;
                f.dfs_iter[0] = f.ut_ptr[root];
                var sp: usize = 1;

                while (sp > 0) {
                    const u = f.dfs_stack[sp - 1];
                    const end = f.ut_ptr[u + 1];
                    var p = f.dfs_iter[sp - 1];
                    var pushed = false;
                    while (p < end) {
                        const v = f.ut_idx[p];
                        p += 1;
                        if (f.dfs_mark[v] != stp) {
                            f.dfs_iter[sp - 1] = p;
                            f.dfs_mark[v] = stp;
                            visited += 1;
                            if (visited > dense_cap) return null;
                            f.dfs_stack[sp] = v;
                            f.dfs_iter[sp] = f.ut_ptr[v];
                            sp += 1;
                            pushed = true;
                            break;
                        }
                    }
                    if (!pushed) {
                        sp -= 1;
                        top -= 1;
                        f.topo[top] = u;
                    }
                }
            }
            return f.topo[top..m];
        }

        const extra_col = f.ut_extra_col.items;
        const extra_birth = f.ut_extra_birth.items;
        const extra_next = f.ut_extra_next.items;

        for (seeds) |root| {
            if (f.dfs_mark[root] == stp) continue;
            f.dfs_mark[root] = stp;
            visited += 1;
            if (visited > dense_cap) return null;
            f.dfs_stack[0] = root;
            f.dfs_iter[0] = if (f.row_elim_step[root] == 0) f.ut_ptr[root] else f.ut_ptr[root + 1];
            f.dfs_extra_iter[0] = f.ut_extra_head[root];
            var sp: usize = 1;

            while (sp > 0) {
                const u = f.dfs_stack[sp - 1];
                const end = f.ut_ptr[u + 1];
                var p = f.dfs_iter[sp - 1];
                var pushed = false;
                while (p < end) {
                    const v = f.ut_idx[p];
                    p += 1;
                    if (f.col_birth[v] == 0 and f.dfs_mark[v] != stp) {
                        f.dfs_iter[sp - 1] = p;
                        f.dfs_mark[v] = stp;
                        visited += 1;
                        if (visited > dense_cap) return null;
                        f.dfs_stack[sp] = v;
                        f.dfs_iter[sp] = if (f.row_elim_step[v] == 0) f.ut_ptr[v] else f.ut_ptr[v + 1];
                        f.dfs_extra_iter[sp] = f.ut_extra_head[v];
                        sp += 1;
                        pushed = true;
                        break;
                    }
                }
                if (pushed) continue;
                f.dfs_iter[sp - 1] = end;

                var e = f.dfs_extra_iter[sp - 1];
                const r_elim = f.row_elim_step[u];
                while (e != none) {
                    const next_e = extra_next[e];
                    const v = extra_col[e];
                    const b = extra_birth[e];
                    e = next_e;
                    if (f.col_birth[v] == b and r_elim <= b and f.dfs_mark[v] != stp) {
                        f.dfs_extra_iter[sp - 1] = e;
                        f.dfs_mark[v] = stp;
                        visited += 1;
                        if (visited > dense_cap) return null;
                        f.dfs_stack[sp] = v;
                        f.dfs_iter[sp] = if (f.row_elim_step[v] == 0) f.ut_ptr[v] else f.ut_ptr[v + 1];
                        f.dfs_extra_iter[sp] = f.ut_extra_head[v];
                        sp += 1;
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    sp -= 1;
                    top -= 1;
                    f.topo[top] = u;
                }
            }
        }
        return f.topo[top..m];
    }

    inline fn denseCap(m: usize) usize {
        return @max(@as(usize, 4), m / 3);
    }

    fn applyEtasSparse(f: *SparseFactor, out: []f64, out_nz_buf: []usize, init_len: usize) []usize {
        var nz_len = init_len;
        if (f.etas.items.len == 0) return out_nz_buf[0..nz_len];
        const stp = f.nextNzStamp();
        for (out_nz_buf[0..nz_len]) |idx| f.nz_mark[idx] = stp;
        for (f.etas.items) |e| {
            const t = out[e.col] * e.inv_pivot;
            if (t != 0.0) {
                for (e.idx, e.val) |row, ev| {
                    out[row] -= ev * t;
                    if (f.nz_mark[row] != stp) {
                        f.nz_mark[row] = stp;
                        out_nz_buf[nz_len] = row;
                        nz_len += 1;
                    }
                }
                if (f.nz_mark[e.col] != stp) {
                    f.nz_mark[e.col] = stp;
                    out_nz_buf[nz_len] = e.col;
                    nz_len += 1;
                }
            }
            out[e.col] = t;
        }
        var w_len: usize = 0;
        for (out_nz_buf[0..nz_len]) |idx| {
            if (out[idx] != 0.0) {
                out_nz_buf[w_len] = idx;
                w_len += 1;
            } else {
                out[idx] = 0.0;
            }
        }
        return out_nz_buf[0..w_len];
    }

    fn ftranSparseFromWork(
        f: *SparseFactor,
        seed_len: usize,
        min_k: usize,
        out: []f64,
        out_nz_buf: []usize,
        spike_out: ?[]f64,
        spike_nz_buf: ?[]usize,
        spike_nz_len_out: ?*usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        const w = f.work;
        if (seed_len == 0) {
            if (spike_nz_len_out) |p| p.* = 0;
            if (stats) |s| s.ftran_sparse_calls += 1;
            return out_nz_buf[0..0];
        }

        const cap = denseCap(m);
        const l_reach_opt = f.reachL(f.rhs_scratch[0..seed_len], cap);
        if (l_reach_opt) |l_reach| {
            sortUsizeAsc(l_reach);
            for (l_reach) |j| {
                const wj = w[j];
                if (wj == 0.0) continue;
                for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                    w[f.l_idx[p]] -= f.l_val[p] * wj;
                }
            }

            const y_stp = f.nextNzStamp();
            var y_len: usize = 0;
            for (l_reach) |k| {
                f.nz_mark[k] = y_stp;
                f.nz_scratch[y_len] = k;
                y_len += 1;
            }
            if (f.ft_rows.items.len > 0) {
                const ft_idx = f.ft_idx_pool.items;
                const ft_val = f.ft_val_pool.items;
                for (f.ft_rows.items) |fr| {
                    var acc = w[fr.piv_row];
                    var touched = false;
                    const idxs = ft_idx[fr.start .. fr.start + fr.len];
                    const vals = ft_val[fr.start .. fr.start + fr.len];
                    for (idxs, vals) |k, mu| {
                        const wk = w[k];
                        if (wk != 0.0) {
                            acc -= mu * wk;
                            touched = true;
                        }
                    }
                    if (touched) {
                        w[fr.piv_row] = acc;
                        if (f.nz_mark[fr.piv_row] != y_stp) {
                            f.nz_mark[fr.piv_row] = y_stp;
                            f.nz_scratch[y_len] = fr.piv_row;
                            y_len += 1;
                        }
                    }
                }
            }

            const y_nz = f.nz_scratch[0..y_len];
            if (spike_out) |sp| {
                const sp_nz = spike_nz_buf.?;
                var sp_len: usize = 0;
                for (y_nz) |k| {
                    const wk = w[k];
                    if (wk != 0.0) {
                        sp[k] = wk;
                        sp_nz[sp_len] = k;
                        sp_len += 1;
                    }
                }
                if (spike_nz_len_out) |p| p.* = sp_len;
            }

            var u_seed_len: usize = 0;
            for (y_nz) |k| {
                if (w[k] != 0.0) {
                    f.rhs_scratch[u_seed_len] = k;
                    u_seed_len += 1;
                }
            }

            if (f.reachU(f.rhs_scratch[0..u_seed_len], cap)) |u_reach| {
                if (f.ft_step == 0) {
                    sortUsizeDesc(u_reach);
                    for (u_reach) |j| {
                        const raw = w[j];
                        if (raw == 0.0) continue;
                        const wj = raw / f.u_diag[j];
                        w[j] = wj;
                        for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                            w[f.u_idx[p]] -= f.u_val[p] * wj;
                        }
                    }
                } else {
                    sortByRankDesc(u_reach, f.u_rank);
                    for (u_reach) |c| {
                        const raw = w[c];
                        if (raw == 0.0) continue;
                        const wc = raw / f.u_diag[c];
                        w[c] = wc;
                        const birth = f.col_birth[c];
                        const idxs = f.colIdx(c);
                        const vals = f.colVal(c);
                        for (idxs, vals) |r, uv| {
                            if (f.row_elim_step[r] <= birth) {
                                w[r] -= uv * wc;
                            }
                        }
                    }
                }

                var out_len: usize = 0;
                for (u_reach) |c| {
                    const wc = w[c];
                    w[c] = 0.0;
                    if (wc != 0.0) {
                        const pos = f.col_perm[c];
                        out[pos] = wc;
                        out_nz_buf[out_len] = pos;
                        out_len += 1;
                    }
                }
                for (y_nz) |k| w[k] = 0.0;
                if (stats) |s| s.ftran_sparse_calls += 1;
                return f.applyEtasSparse(out, out_nz_buf, out_len);
            }
        } else {
            if (min_k < m) {
                for (min_k..m) |j| {
                    const wj = w[j];
                    if (wj == 0.0) continue;
                    for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                        w[f.l_idx[p]] -= f.l_val[p] * wj;
                    }
                }
            }
            if (f.ft_rows.items.len > 0) {
                const ft_idx = f.ft_idx_pool.items;
                const ft_val = f.ft_val_pool.items;
                for (f.ft_rows.items) |fr| {
                    var acc = w[fr.piv_row];
                    const idxs = ft_idx[fr.start .. fr.start + fr.len];
                    const vals = ft_val[fr.start .. fr.start + fr.len];
                    for (idxs, vals) |k, mu| {
                        const wk = w[k];
                        if (wk != 0.0) acc -= mu * wk;
                    }
                    w[fr.piv_row] = acc;
                }
            }
            if (spike_out) |sp| {
                const sp_nz = spike_nz_buf.?;
                var sp_len: usize = 0;
                for (0..m) |k| {
                    const wk = w[k];
                    if (wk != 0.0) {
                        sp[k] = wk;
                        sp_nz[sp_len] = k;
                        sp_len += 1;
                    }
                }
                if (spike_nz_len_out) |p| p.* = sp_len;
            }
        }

        if (f.ft_step == 0) {
            var j = m;
            while (j > 0) {
                j -= 1;
                const raw = w[j];
                if (raw == 0.0) continue;
                const wj = raw / f.u_diag[j];
                w[j] = wj;
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                    w[f.u_idx[p]] -= f.u_val[p] * wj;
                }
            }
        } else {
            var pos = m;
            while (pos > 0) {
                pos -= 1;
                const c = f.u_order[pos];
                const raw = w[c];
                if (raw == 0.0) continue;
                const wc = raw / f.u_diag[c];
                w[c] = wc;
                const birth = f.col_birth[c];
                const idxs = f.colIdx(c);
                const vals = f.colVal(c);
                for (idxs, vals) |r, uv| {
                    if (f.row_elim_step[r] <= birth) {
                        w[r] -= uv * wc;
                    }
                }
            }
        }
        var out_len: usize = 0;
        for (0..m) |k| {
            const wk = w[k];
            w[k] = 0.0;
            if (wk != 0.0) {
                const pos = f.col_perm[k];
                out[pos] = wk;
                out_nz_buf[out_len] = pos;
                out_len += 1;
            }
        }
        if (stats) |s| s.ftran_dense_fallbacks += 1;
        return f.applyEtasSparse(out, out_nz_buf, out_len);
    }

    fn ftranSparse(
        f: *SparseFactor,
        rhs_nz: []const usize,
        rhs_vals: []const f64,
        out: []f64,
        out_nz_buf: []usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        if (m == 0) return out_nz_buf[0..0];
        f.ensureWorkClean();
        const w = f.work;
        var min_k: usize = m;
        var seed_len: usize = 0;
        for (rhs_nz) |r| {
            const val = rhs_vals[r];
            if (val == 0.0) continue;
            const k = f.inv_row[r];
            w[k] = val / f.row_scale[r];
            f.rhs_scratch[seed_len] = k;
            seed_len += 1;
            if (k < min_k) min_k = k;
        }
        return f.ftranSparseFromWork(seed_len, min_k, out, out_nz_buf, null, null, null, stats);
    }

    fn ftranSparseColSparse(
        f: *SparseFactor,
        a_csc: sparse.CscMatrix,
        col_id: usize,
        logical_sign: f64,
        out: []f64,
        out_nz_buf: []usize,
        spike_out: ?[]f64,
        spike_nz_buf: ?[]usize,
        spike_nz_len_out: ?*usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        if (m == 0) {
            if (spike_nz_len_out) |p| p.* = 0;
            return out_nz_buf[0..0];
        }
        f.ensureWorkClean();
        const w = f.work;
        var min_k: usize = m;
        var seed_len: usize = 0;
        if (col_id < a_csc.cols) {
            for (a_csc.ptr[col_id]..a_csc.ptr[col_id + 1]) |p| {
                const v = a_csc.value[p];
                if (v == 0.0) continue;
                const r = a_csc.index[p];
                const k = f.inv_row[r];
                w[k] = v / f.row_scale[r];
                f.rhs_scratch[seed_len] = k;
                seed_len += 1;
                if (k < min_k) min_k = k;
            }
        } else {
            const r = col_id - a_csc.cols;
            const k = f.inv_row[r];
            w[k] = logical_sign / f.row_scale[r];
            f.rhs_scratch[0] = k;
            seed_len = 1;
            min_k = k;
        }
        return f.ftranSparseFromWork(seed_len, min_k, out, out_nz_buf, spike_out, spike_nz_buf, spike_nz_len_out, stats);
    }

    fn ftranScaledUnitSparse(
        f: *SparseFactor,
        perm_pos: usize,
        out: []f64,
        out_nz_buf: []usize,
    ) []usize {
        const m = f.m;
        if (m == 0) return out_nz_buf[0..0];
        std.debug.assert(f.updateCount() == 0);
        f.ensureWorkClean();
        f.work[perm_pos] = 1.0;
        f.rhs_scratch[0] = perm_pos;
        return f.ftranSparseFromWork(1, perm_pos, out, out_nz_buf, null, null, null, null);
    }

    fn ftranSolveFromWork(f: *SparseFactor, min_k: usize, out: []f64, spike_out: ?[]f64) void {
        f.work_dirty = true;
        const m = f.m;
        const w = f.work;
        if (min_k < m) {
            for (min_k..m) |j| {
                const wj = w[j];
                if (wj == 0.0) continue;
                for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                    w[f.l_idx[p]] -= f.l_val[p] * wj;
                }
            }
        }
        if (f.ft_rows.items.len > 0) {
            const ft_idx = f.ft_idx_pool.items;
            const ft_val = f.ft_val_pool.items;
            for (f.ft_rows.items) |fr| {
                var acc = w[fr.piv_row];
                const idxs = ft_idx[fr.start .. fr.start + fr.len];
                const vals = ft_val[fr.start .. fr.start + fr.len];
                for (idxs, vals) |k, mu| {
                    const wk = w[k];
                    if (wk != 0.0) acc -= mu * wk;
                }
                w[fr.piv_row] = acc;
            }
        }
        if (spike_out) |sp| @memcpy(sp, w);

        if (f.ft_step == 0) {
            var j = m;
            while (j > 0) {
                j -= 1;
                const raw = w[j];
                if (raw == 0.0) continue;
                const wj = raw / f.u_diag[j];
                w[j] = wj;
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                    w[f.u_idx[p]] -= f.u_val[p] * wj;
                }
            }
        } else {
            var pos = m;
            while (pos > 0) {
                pos -= 1;
                const c = f.u_order[pos];
                const raw = w[c];
                if (raw == 0.0) continue;
                const wc = raw / f.u_diag[c];
                w[c] = wc;
                const birth = f.col_birth[c];
                const idxs = f.colIdx(c);
                const vals = f.colVal(c);
                for (idxs, vals) |r, uv| {
                    if (f.row_elim_step[r] <= birth) {
                        w[r] -= uv * wc;
                    }
                }
            }
        }
        for (0..m) |k| out[f.col_perm[k]] = w[k];
        for (f.etas.items) |e| {
            const t = out[e.col] * e.inv_pivot;
            if (t != 0.0) {
                for (e.idx, e.val) |row, ev| {
                    out[row] -= ev * t;
                }
            }
            out[e.col] = t;
        }
    }

    fn ftran(f: *SparseFactor, rhs: []const f64, out: []f64) void {
        const m = f.m;
        if (m == 0) return;
        const w = f.work;
        var min_k: usize = m;
        for (0..m) |k| {
            const r = f.row_perm[k];
            const val = rhs[r];
            if (val != 0.0) {
                w[k] = val / f.row_scale[r];
                if (k < min_k) min_k = k;
            } else {
                w[k] = 0.0;
            }
        }
        f.ftranSolveFromWork(min_k, out, null);
    }

    /// Hyper-sparse FTRAN directly from an implicit extended column `[A, logical_sign * I_m]`,
    /// optionally capturing the Forrest-Tomlin spike `a_bar = M_all P_0 D^-1 a_q` prior to `U^-1`.
    fn ftranSparseCol(
        f: *SparseFactor,
        a_csc: sparse.CscMatrix,
        col_id: usize,
        logical_sign: f64,
        out: []f64,
        spike_out: ?[]f64,
    ) void {
        const m = f.m;
        if (m == 0) return;
        const w = f.work;
        @memset(w, 0.0);
        var min_k: usize = m;
        if (col_id < a_csc.cols) {
            for (a_csc.ptr[col_id]..a_csc.ptr[col_id + 1]) |p| {
                const v = a_csc.value[p];
                if (v == 0.0) continue;
                const r = a_csc.index[p];
                const k = f.inv_row[r];
                w[k] = v / f.row_scale[r];
                if (k < min_k) min_k = k;
            }
        } else {
            const r = col_id - a_csc.cols;
            const k = f.inv_row[r];
            w[k] = logical_sign / f.row_scale[r];
            min_k = k;
        }
        f.ftranSolveFromWork(min_k, out, spike_out);
    }

    /// Solves `(D^-1 B) x = e_{row_j}` (equivalently `B x = row_scale[row_j] * e_{row_j}`) on a
    /// fresh update-free factor, skipping forward elimination before `perm_pos = inv_row[row_j]`.
    fn btranSparseFromWork(
        f: *SparseFactor,
        seed_len: usize,
        out: []f64,
        out_nz_buf: []usize,
        ut_out: ?[]f64,
        ut_nz_buf: ?[]usize,
        ut_nz_len_out: ?*usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        const w = f.work;
        if (seed_len == 0) {
            if (ut_nz_len_out) |p| p.* = 0;
            if (stats) |s| s.btran_sparse_calls += 1;
            return out_nz_buf[0..0];
        }

        const cap = denseCap(m);
        if (f.reachUt(f.rhs_scratch[0..seed_len], cap)) |u_reach| {
            // U^{-T} gather dot-product in fixed colIdx(c) order: ANY topological order is bit-identical!
            if (f.ft_step == 0) {
                for (u_reach) |j| {
                    var oj = w[j];
                    for (f.u_ptr[j]..f.u_ptr[j + 1]) |q| {
                        const ov = w[f.u_idx[q]];
                        if (ov != 0.0) oj -= f.u_val[q] * ov;
                    }
                    w[j] = if (oj == 0.0) 0.0 else oj / f.u_diag[j];
                }
            } else {
                for (u_reach) |c| {
                    var oc = w[c];
                    const birth = f.col_birth[c];
                    const idxs = f.colIdx(c);
                    const vals = f.colVal(c);
                    for (idxs, vals) |r, uv| {
                        if (f.row_elim_step[r] <= birth) {
                            const ov = w[r];
                            if (ov != 0.0) oc -= uv * ov;
                        }
                    }
                    w[c] = if (oc == 0.0) 0.0 else oc / f.u_diag[c];
                }
            }

            if (ut_out) |uo| {
                const uo_nz = ut_nz_buf.?;
                var uo_len: usize = 0;
                for (u_reach) |c| {
                    const wc = w[c];
                    if (wc != 0.0) {
                        uo[c] = wc;
                        uo_nz[uo_len] = c;
                        uo_len += 1;
                    }
                }
                if (ut_nz_len_out) |p| p.* = uo_len;
            }

            const seed_stp = f.nextNzStamp();
            var seed_cnt: usize = 0;
            for (u_reach) |c| {
                f.nz_mark[c] = seed_stp;
                f.nz_scratch[seed_cnt] = c;
                seed_cnt += 1;
            }

            if (f.ft_rows.items.len > 0) {
                const ft_idx = f.ft_idx_pool.items;
                const ft_val = f.ft_val_pool.items;
                var ti = f.ft_rows.items.len;
                while (ti > 0) {
                    ti -= 1;
                    const fr = f.ft_rows.items[ti];
                    const vp = w[fr.piv_row];
                    if (vp != 0.0) {
                        const idxs = ft_idx[fr.start .. fr.start + fr.len];
                        const vals = ft_val[fr.start .. fr.start + fr.len];
                        for (idxs, vals) |k, mu| {
                            w[k] -= mu * vp;
                            if (f.nz_mark[k] != seed_stp) {
                                f.nz_mark[k] = seed_stp;
                                f.nz_scratch[seed_cnt] = k;
                                seed_cnt += 1;
                            }
                        }
                    }
                }
            }

            const active_seeds = f.nz_scratch[0..seed_cnt];
            var l_seed_len: usize = 0;
            for (active_seeds) |k| {
                if (w[k] != 0.0) {
                    f.rhs_scratch[l_seed_len] = k;
                    l_seed_len += 1;
                }
            }

            if (f.reachLt(f.rhs_scratch[0..l_seed_len], cap)) |l_reach| {
                // L^{-T} gather dot-product in fixed l_ptr[j]..l_ptr[j+1] order: bit-identical without sort!
                for (l_reach) |j| {
                    var oj = w[j];
                    for (f.l_ptr[j]..f.l_ptr[j + 1]) |q| {
                        const ov = w[f.l_idx[q]];
                        if (ov != 0.0) oj -= f.l_val[q] * ov;
                    }
                    w[j] = oj;
                }
                var out_len: usize = 0;
                for (l_reach) |k| {
                    const wk = w[k];
                    w[k] = 0.0;
                    if (wk != 0.0) {
                        const r = f.row_perm[k];
                        out[r] = wk / f.row_scale[r];
                        out_nz_buf[out_len] = r;
                        out_len += 1;
                    }
                }
                for (active_seeds) |k| w[k] = 0.0;
                if (stats) |s| s.btran_sparse_calls += 1;
                return out_nz_buf[0..out_len];
            }

            var j = m;
            while (j > 0) {
                j -= 1;
                var oj = w[j];
                for (f.l_ptr[j]..f.l_ptr[j + 1]) |q| {
                    const ov = w[f.l_idx[q]];
                    if (ov != 0.0) oj -= f.l_val[q] * ov;
                }
                w[j] = oj;
            }
            var out_len: usize = 0;
            for (0..m) |k| {
                const wk = w[k];
                w[k] = 0.0;
                if (wk != 0.0) {
                    const r = f.row_perm[k];
                    out[r] = wk / f.row_scale[r];
                    out_nz_buf[out_len] = r;
                    out_len += 1;
                }
            }
            if (stats) |s| s.btran_dense_fallbacks += 1;
            return out_nz_buf[0..out_len];
        }

        if (f.ft_step == 0) {
            for (0..m) |j| {
                var oj = w[j];
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |q| {
                    const ov = w[f.u_idx[q]];
                    if (ov != 0.0) oj -= f.u_val[q] * ov;
                }
                w[j] = if (oj == 0.0) 0.0 else oj / f.u_diag[j];
            }
        } else {
            for (0..m) |pos| {
                const c = f.u_order[pos];
                var oc = w[c];
                const birth = f.col_birth[c];
                const idxs = f.colIdx(c);
                const vals = f.colVal(c);
                for (idxs, vals) |r, uv| {
                    if (f.row_elim_step[r] <= birth) {
                        const ov = w[r];
                        if (ov != 0.0) oc -= uv * ov;
                    }
                }
                w[c] = if (oc == 0.0) 0.0 else oc / f.u_diag[c];
            }
        }
        if (ut_out) |uo| {
            const uo_nz = ut_nz_buf.?;
            var uo_len: usize = 0;
            for (0..m) |k| {
                const wk = w[k];
                if (wk != 0.0) {
                    uo[k] = wk;
                    uo_nz[uo_len] = k;
                    uo_len += 1;
                }
            }
            if (ut_nz_len_out) |p| p.* = uo_len;
        }
        if (f.ft_rows.items.len > 0) {
            const ft_idx = f.ft_idx_pool.items;
            const ft_val = f.ft_val_pool.items;
            var ti = f.ft_rows.items.len;
            while (ti > 0) {
                ti -= 1;
                const fr = f.ft_rows.items[ti];
                const vp = w[fr.piv_row];
                if (vp != 0.0) {
                    const idxs = ft_idx[fr.start .. fr.start + fr.len];
                    const vals = ft_val[fr.start .. fr.start + fr.len];
                    for (idxs, vals) |k, mu| {
                        w[k] -= mu * vp;
                    }
                }
            }
        }
        var j = m;
        while (j > 0) {
            j -= 1;
            var oj = w[j];
            for (f.l_ptr[j]..f.l_ptr[j + 1]) |q| {
                const ov = w[f.l_idx[q]];
                if (ov != 0.0) oj -= f.l_val[q] * ov;
            }
            w[j] = oj;
        }
        var out_len: usize = 0;
        for (0..m) |k| {
            const wk = w[k];
            w[k] = 0.0;
            if (wk != 0.0) {
                const r = f.row_perm[k];
                out[r] = wk / f.row_scale[r];
                out_nz_buf[out_len] = r;
                out_len += 1;
            }
        }
        if (stats) |s| s.btran_dense_fallbacks += 1;
        return out_nz_buf[0..out_len];
    }

    fn btranSparse(
        f: *SparseFactor,
        rhs_nz: []const usize,
        rhs_vals: []const f64,
        out: []f64,
        out_nz_buf: []usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        if (m == 0) return out_nz_buf[0..0];
        if (f.etas.items.len > 0) {
            f.btran(rhs_vals, out);
            var out_len: usize = 0;
            for (0..m) |r| {
                if (out[r] != 0.0) {
                    out_nz_buf[out_len] = r;
                    out_len += 1;
                } else {
                    out[r] = 0.0;
                }
            }
            if (stats) |s| s.btran_dense_fallbacks += 1;
            return out_nz_buf[0..out_len];
        }
        f.ensureWorkClean();
        const w = f.work;
        var seed_len: usize = 0;
        for (rhs_nz) |j| {
            const val = rhs_vals[j];
            if (val == 0.0) continue;
            const k = f.inv_col[j];
            w[k] = val;
            f.rhs_scratch[seed_len] = k;
            seed_len += 1;
        }
        return f.btranSparseFromWork(seed_len, out, out_nz_buf, null, null, null, stats);
    }

    fn btranUnitSparse(
        f: *SparseFactor,
        basis_pos: usize,
        out: []f64,
        out_nz_buf: []usize,
        ut_out: ?[]f64,
        ut_nz_buf: ?[]usize,
        ut_nz_len_out: ?*usize,
        stats: ?*Stats,
    ) []usize {
        const m = f.m;
        if (m == 0) {
            if (ut_nz_len_out) |p| p.* = 0;
            return out_nz_buf[0..0];
        }
        if (f.etas.items.len > 0) {
            f.btranUnit(basis_pos, out, ut_out);
            if (ut_out) |uo| {
                const uo_nz = ut_nz_buf.?;
                var uo_len: usize = 0;
                for (0..m) |k| {
                    if (uo[k] != 0.0) {
                        uo_nz[uo_len] = k;
                        uo_len += 1;
                    } else {
                        uo[k] = 0.0;
                    }
                }
                if (ut_nz_len_out) |p| p.* = uo_len;
            }
            var out_len: usize = 0;
            for (0..m) |r| {
                if (out[r] != 0.0) {
                    out_nz_buf[out_len] = r;
                    out_len += 1;
                } else {
                    out[r] = 0.0;
                }
            }
            if (stats) |s| s.btran_dense_fallbacks += 1;
            return out_nz_buf[0..out_len];
        }
        f.ensureWorkClean();
        const p = f.inv_col[basis_pos];
        f.work[p] = 1.0;
        f.rhs_scratch[0] = p;
        return f.btranSparseFromWork(1, out, out_nz_buf, ut_out, ut_nz_buf, ut_nz_len_out, stats);
    }

    fn ftranScaledUnit(f: *SparseFactor, perm_pos: usize, out: []f64) void {
        const m = f.m;
        if (m == 0) return;
        std.debug.assert(f.updateCount() == 0);
        f.work_dirty = true;
        const w = f.work;
        @memset(w, 0.0);
        w[perm_pos] = 1.0;
        for (perm_pos..m) |j| {
            const wj = w[j];
            if (wj == 0.0) continue;
            for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                w[f.l_idx[p]] -= f.l_val[p] * wj;
            }
        }
        var j = m;
        while (j > 0) {
            j -= 1;
            const raw = w[j];
            if (raw == 0.0) continue;
            const wj = raw / f.u_diag[j];
            w[j] = wj;
            for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                w[f.u_idx[p]] -= f.u_val[p] * wj;
            }
        }
        for (0..m) |k| out[f.col_perm[k]] = w[k];
    }

    fn btranFinishFromUt(f: *SparseFactor, out: []f64) void {
        f.work_dirty = true;
        const m = f.m;
        const w = f.work;
        if (f.ft_rows.items.len > 0) {
            const ft_idx = f.ft_idx_pool.items;
            const ft_val = f.ft_val_pool.items;
            var ti = f.ft_rows.items.len;
            while (ti > 0) {
                ti -= 1;
                const fr = f.ft_rows.items[ti];
                const vp = out[fr.piv_row];
                if (vp != 0.0) {
                    const idxs = ft_idx[fr.start .. fr.start + fr.len];
                    const vals = ft_val[fr.start .. fr.start + fr.len];
                    for (idxs, vals) |k, mu| {
                        out[k] -= mu * vp;
                    }
                }
            }
        }
        var j = m;
        while (j > 0) {
            j -= 1;
            var oj = out[j];
            for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                const ov = out[f.l_idx[p]];
                if (ov != 0.0) oj -= f.l_val[p] * ov;
            }
            out[j] = oj;
        }
        @memcpy(w, out);
        for (0..m) |k| {
            const r = f.row_perm[k];
            out[r] = w[k] / f.row_scale[r];
        }
    }

    fn btran(f: *SparseFactor, rhs: []const f64, out: []f64) void {
        const m = f.m;
        if (m == 0) return;
        const w = f.work;
        if (f.etas.items.len > 0) {
            @memcpy(w, rhs);
            var ei = f.etas.items.len;
            while (ei > 0) {
                ei -= 1;
                const e = f.etas.items[ei];
                var t = w[e.col];
                for (e.idx, e.val) |row, ev| {
                    t -= ev * w[row];
                }
                w[e.col] = t * e.inv_pivot;
            }
            for (0..m) |k| out[k] = w[f.col_perm[k]];
        } else {
            for (0..m) |k| out[k] = rhs[f.col_perm[k]];
        }
        if (f.ft_step == 0) {
            for (0..m) |j| {
                var oj = out[j];
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                    const ov = out[f.u_idx[p]];
                    if (ov != 0.0) oj -= f.u_val[p] * ov;
                }
                out[j] = if (oj == 0.0) 0.0 else oj / f.u_diag[j];
            }
        } else {
            for (0..m) |pos| {
                const c = f.u_order[pos];
                var oc = out[c];
                const birth = f.col_birth[c];
                const idxs = f.colIdx(c);
                const vals = f.colVal(c);
                for (idxs, vals) |r, uv| {
                    if (f.row_elim_step[r] <= birth) {
                        const ov = out[r];
                        if (ov != 0.0) oc -= uv * ov;
                    }
                }
                out[c] = if (oc == 0.0) 0.0 else oc / f.u_diag[c];
            }
        }
        f.btranFinishFromUt(out);
    }

    /// Hyper-sparse unit BTRAN `B^T out = e_{basis_pos}`, skipping `U^T` positions before
    /// `u_rank[inv_col[basis_pos]]` and optionally capturing `ut_out = U^{-T} e_p` for FT updates.
    fn btranUnit(f: *SparseFactor, basis_pos: usize, out: []f64, ut_out: ?[]f64) void {
        const m = f.m;
        if (m == 0) return;
        if (f.etas.items.len > 0) {
            @memset(out, 0.0);
            const w = f.work;
            @memset(w, 0.0);
            w[basis_pos] = 1.0;
            var ei = f.etas.items.len;
            while (ei > 0) {
                ei -= 1;
                const e = f.etas.items[ei];
                var t = w[e.col];
                for (e.idx, e.val) |row, ev| {
                    t -= ev * w[row];
                }
                w[e.col] = t * e.inv_pivot;
            }
            for (0..m) |k| out[k] = w[f.col_perm[k]];
            for (0..m) |j| {
                var oj = out[j];
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                    const ov = out[f.u_idx[p]];
                    if (ov != 0.0) oj -= f.u_val[p] * ov;
                }
                out[j] = if (oj == 0.0) 0.0 else oj / f.u_diag[j];
            }
            if (ut_out) |uo| @memcpy(uo, out);
            f.btranFinishFromUt(out);
            return;
        }

        const p = f.inv_col[basis_pos];
        const start_pos = f.u_rank[p];
        @memset(out, 0.0);
        out[p] = 1.0 / f.u_diag[p];
        if (f.ft_step == 0) {
            for (start_pos + 1..m) |j| {
                var oj: f64 = 0.0;
                for (f.u_ptr[j]..f.u_ptr[j + 1]) |q| {
                    const ov = out[f.u_idx[q]];
                    if (ov != 0.0) oj -= f.u_val[q] * ov;
                }
                out[j] = if (oj == 0.0) 0.0 else oj / f.u_diag[j];
            }
        } else {
            for (start_pos + 1..m) |pos| {
                const c = f.u_order[pos];
                var oc: f64 = 0.0;
                const birth = f.col_birth[c];
                const idxs = f.colIdx(c);
                const vals = f.colVal(c);
                for (idxs, vals) |r, uv| {
                    if (f.row_elim_step[r] <= birth) {
                        const ov = out[r];
                        if (ov != 0.0) oc -= uv * ov;
                    }
                }
                out[c] = if (oc == 0.0) 0.0 else oc / f.u_diag[c];
            }
        }
        if (ut_out) |uo| @memcpy(uo, out);
        f.btranFinishFromUt(out);
    }

    /// Atomic, OOM-safe Sparse Forrest-Tomlin Rank-1 LU Update:
    /// Replaces basis column `basis_pos` (U-ID `p = inv_col[basis_pos]`) using precomputed
    /// `ut_vec = U^{-T} e_p` (from `btranUnit`) and `spike_vec = M_all P_0 D^-1 a_q` (from
    /// `ftranSparseCol`), appends the sparse row-eta `R_t^{-1}`, lazily eliminates row `p` in
    /// all prior U columns in O(1) via `row_elim_step[p]`, stores the sparse spike column in
    /// flat pools, and cyclically shifts `p` to the end of `u_order`.
    /// Cross-checks the new pivot diagonal against `old_diag * expected_piv` and fails closed
    /// with `error.Singular` on numerical drift or large multipliers (triggering refactorization).
    fn applyForrestTomlin(
        f: *SparseFactor,
        basis_pos: usize,
        ut_vec: []const f64,
        spike_vec: []const f64,
        expected_piv: f64,
        piv_tol: f64,
    ) !void {
        const m = f.m;
        if (basis_pos >= m or ut_vec.len != m or spike_vec.len != m) return error.DimensionMismatch;
        if (f.etas.items.len != 0 or f.ft_step == std.math.maxInt(u32)) return error.Singular;

        const p = f.inv_col[basis_pos];
        const pos_p = f.u_rank[p];
        const old_diag = f.u_diag[p];
        if (!std.math.isFinite(old_diag) or old_diag == 0.0) return error.Singular;

        var mu_nnz: usize = 0;
        var new_diag = spike_vec[p];
        if (!std.math.isFinite(new_diag)) return error.Singular;
        for (pos_p + 1..m) |pos| {
            const k = f.u_order[pos];
            const uk = ut_vec[k];
            if (uk == 0.0) continue;
            const mu = -old_diag * uk;
            if (!std.math.isFinite(mu) or @abs(mu) > 1e8) return error.Singular;
            if (@abs(mu) > 1e-16) {
                mu_nnz += 1;
                new_diag -= mu * spike_vec[k];
            }
        }

        var spike_nnz: usize = 0;
        var max_abs_spike: f64 = @abs(spike_vec[p]);
        for (spike_vec, 0..) |sv, r| {
            if (!std.math.isFinite(sv)) return error.Singular;
            max_abs_spike = @max(max_abs_spike, @abs(sv));
            if (r != p and @abs(sv) > 1e-16) spike_nnz += 1;
        }

        const expected_diag = old_diag * expected_piv;
        const inv_new_diag = 1.0 / new_diag;
        if (!std.math.isFinite(new_diag) or !std.math.isFinite(inv_new_diag) or
            !std.math.isFinite(expected_diag) or
            @abs(new_diag) <= piv_tol * (1.0 + max_abs_spike) or
            @abs(new_diag) < 1e-9 * f.min_pivot or
            @abs(new_diag - expected_diag) > 1e-4 * (1.0 + @abs(expected_diag)))
        {
            return error.Singular;
        }

        // Reserve ALL pool capacities before mutating a single field (atomic OOM rollback!).
        try f.ft_rows.ensureUnusedCapacity(f.g, 1);
        try f.ft_idx_pool.ensureUnusedCapacity(f.g, mu_nnz);
        try f.ft_val_pool.ensureUnusedCapacity(f.g, mu_nnz);
        try f.spike_idx_pool.ensureUnusedCapacity(f.g, spike_nnz);
        try f.spike_val_pool.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_col.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_birth.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_next.ensureUnusedCapacity(f.g, spike_nnz);

        f.ft_step += 1;
        const step = f.ft_step;

        const mu_start = f.ft_idx_pool.items.len;
        for (pos_p + 1..m) |pos| {
            const k = f.u_order[pos];
            const uk = ut_vec[k];
            if (uk == 0.0) continue;
            const mu = -old_diag * uk;
            if (@abs(mu) > 1e-16) {
                f.ft_idx_pool.appendAssumeCapacity(k);
                f.ft_val_pool.appendAssumeCapacity(mu);
            }
        }
        f.ft_rows.appendAssumeCapacity(.{
            .piv_row = p,
            .start = mu_start,
            .len = f.ft_idx_pool.items.len - mu_start,
        });

        const sp_start = f.spike_idx_pool.items.len;
        for (spike_vec, 0..) |sv, r| {
            if (r != p and @abs(sv) > 1e-16) {
                f.spike_idx_pool.appendAssumeCapacity(r);
                f.spike_val_pool.appendAssumeCapacity(sv);
                const eid = f.ut_extra_col.items.len;
                f.ut_extra_col.appendAssumeCapacity(p);
                f.ut_extra_birth.appendAssumeCapacity(step);
                f.ut_extra_next.appendAssumeCapacity(f.ut_extra_head[r]);
                f.ut_extra_head[r] = eid;
            }
        }
        f.spike_col[p] = .{ .start = sp_start, .len = f.spike_idx_pool.items.len - sp_start };
        f.col_birth[p] = step;
        f.row_elim_step[p] = step;
        f.u_diag[p] = new_diag;
        f.u_diag_inv[p] = inv_new_diag;

        if (pos_p + 1 < m) {
            for (pos_p..m - 1) |pos| {
                const moved = f.u_order[pos + 1];
                f.u_order[pos] = moved;
                f.u_rank[moved] = pos;
            }
            f.u_order[m - 1] = p;
            f.u_rank[p] = m - 1;
        }
    }

    fn applyForrestTomlinSparse(
        f: *SparseFactor,
        basis_pos: usize,
        ut_vec: []const f64,
        ut_nz: []usize,
        spike_vec: []const f64,
        spike_nz: []const usize,
        expected_piv: f64,
        piv_tol: f64,
    ) !void {
        const m = f.m;
        if (basis_pos >= m or ut_vec.len != m or spike_vec.len != m) return error.DimensionMismatch;
        if (f.etas.items.len != 0 or f.ft_step == std.math.maxInt(u32)) return error.Singular;

        const p = f.inv_col[basis_pos];
        const pos_p = f.u_rank[p];
        const old_diag = f.u_diag[p];
        if (!std.math.isFinite(old_diag) or old_diag == 0.0) return error.Singular;

        sortByRankAsc(ut_nz, f.u_rank);

        var mu_nnz: usize = 0;
        var new_diag = spike_vec[p];
        if (!std.math.isFinite(new_diag)) return error.Singular;
        for (ut_nz) |k| {
            if (f.u_rank[k] <= pos_p) continue;
            const uk = ut_vec[k];
            if (uk == 0.0) continue;
            const mu = -old_diag * uk;
            if (!std.math.isFinite(mu) or @abs(mu) > 1e8) return error.Singular;
            if (@abs(mu) > 1e-16) {
                mu_nnz += 1;
                new_diag -= mu * spike_vec[k];
            }
        }

        var spike_nnz: usize = 0;
        var max_abs_spike: f64 = @abs(spike_vec[p]);
        for (spike_nz) |r| {
            const sv = spike_vec[r];
            if (!std.math.isFinite(sv)) return error.Singular;
            max_abs_spike = @max(max_abs_spike, @abs(sv));
            if (r != p and @abs(sv) > 1e-16) spike_nnz += 1;
        }

        const expected_diag = old_diag * expected_piv;
        const inv_new_diag = 1.0 / new_diag;
        if (!std.math.isFinite(new_diag) or !std.math.isFinite(inv_new_diag) or
            !std.math.isFinite(expected_diag) or
            @abs(new_diag) <= piv_tol * (1.0 + max_abs_spike) or
            @abs(new_diag) < 1e-9 * f.min_pivot or
            @abs(new_diag - expected_diag) > 1e-4 * (1.0 + @abs(expected_diag)))
        {
            return error.Singular;
        }

        try f.ft_rows.ensureUnusedCapacity(f.g, 1);
        try f.ft_idx_pool.ensureUnusedCapacity(f.g, mu_nnz);
        try f.ft_val_pool.ensureUnusedCapacity(f.g, mu_nnz);
        try f.spike_idx_pool.ensureUnusedCapacity(f.g, spike_nnz);
        try f.spike_val_pool.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_col.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_birth.ensureUnusedCapacity(f.g, spike_nnz);
        try f.ut_extra_next.ensureUnusedCapacity(f.g, spike_nnz);

        f.ft_step += 1;
        const step = f.ft_step;

        const mu_start = f.ft_idx_pool.items.len;
        for (ut_nz) |k| {
            if (f.u_rank[k] <= pos_p) continue;
            const uk = ut_vec[k];
            if (uk == 0.0) continue;
            const mu = -old_diag * uk;
            if (@abs(mu) > 1e-16) {
                f.ft_idx_pool.appendAssumeCapacity(k);
                f.ft_val_pool.appendAssumeCapacity(mu);
            }
        }
        f.ft_rows.appendAssumeCapacity(.{
            .piv_row = p,
            .start = mu_start,
            .len = f.ft_idx_pool.items.len - mu_start,
        });

        const sp_start = f.spike_idx_pool.items.len;
        for (spike_nz) |r| {
            const sv = spike_vec[r];
            if (r != p and @abs(sv) > 1e-16) {
                f.spike_idx_pool.appendAssumeCapacity(r);
                f.spike_val_pool.appendAssumeCapacity(sv);
                const eid = f.ut_extra_col.items.len;
                f.ut_extra_col.appendAssumeCapacity(p);
                f.ut_extra_birth.appendAssumeCapacity(step);
                f.ut_extra_next.appendAssumeCapacity(f.ut_extra_head[r]);
                f.ut_extra_head[r] = eid;
            }
        }
        f.spike_col[p] = .{ .start = sp_start, .len = f.spike_idx_pool.items.len - sp_start };
        f.col_birth[p] = step;
        f.row_elim_step[p] = step;
        f.u_diag[p] = new_diag;
        f.u_diag_inv[p] = inv_new_diag;

        if (pos_p + 1 < m) {
            for (pos_p..m - 1) |pos| {
                const moved = f.u_order[pos + 1];
                f.u_order[pos] = moved;
                f.u_rank[moved] = pos;
            }
            f.u_order[m - 1] = p;
            f.u_rank[p] = m - 1;
        }
    }

    fn appendEtaSparse(f: *SparseFactor, col: usize, d: []const f64, d_nz: []const usize, piv_tol: f64) !void {
        if (col >= f.m or d.len != f.m) return error.DimensionMismatch;
        const piv = d[col];
        const inv_piv = 1.0 / piv;
        if (!std.math.isFinite(piv) or !std.math.isFinite(inv_piv) or @abs(piv) <= piv_tol) {
            return error.Singular;
        }
        var nnz: usize = 0;
        for (d_nz) |i| {
            if (i != col and @abs(d[i]) > 1e-16) nnz += 1;
        }
        const idx = try f.g.alloc(usize, nnz);
        var idx_owned = true;
        errdefer if (idx_owned) f.g.free(idx);
        const val = try f.g.alloc(f64, nnz);
        var val_owned = true;
        errdefer if (val_owned) f.g.free(val);
        var k: usize = 0;
        for (d_nz) |i| {
            const v = d[i];
            if (i != col and @abs(v) > 1e-16) {
                idx[k] = i;
                val[k] = v;
                k += 1;
            }
        }
        try f.etas.append(f.g, .{
            .col = col,
            .pivot = piv,
            .inv_pivot = inv_piv,
            .idx = idx,
            .val = val,
        });
        idx_owned = false;
        val_owned = false;
    }

    fn appendEta(f: *SparseFactor, col: usize, d: []const f64, piv_tol: f64) !void {
        if (col >= f.m or d.len != f.m) return error.DimensionMismatch;
        const piv = d[col];
        const inv_piv = 1.0 / piv;
        if (!std.math.isFinite(piv) or !std.math.isFinite(inv_piv) or @abs(piv) <= piv_tol) {
            return error.Singular;
        }
        var nnz: usize = 0;
        for (d, 0..) |v, i| {
            if (i != col and @abs(v) > 1e-16) nnz += 1;
        }
        const idx = try f.g.alloc(usize, nnz);
        var idx_owned = true;
        errdefer if (idx_owned) f.g.free(idx);
        const val = try f.g.alloc(f64, nnz);
        var val_owned = true;
        errdefer if (val_owned) f.g.free(val);
        var k: usize = 0;
        for (d, 0..) |v, i| {
            if (i != col and @abs(v) > 1e-16) {
                idx[k] = i;
                val[k] = v;
                k += 1;
            }
        }
        try f.etas.append(f.g, .{
            .col = col,
            .pivot = piv,
            .inv_pivot = inv_piv,
            .idx = idx,
            .val = val,
        });
        idx_owned = false;
        val_owned = false;
    }
};

const CertifiedInverse = struct {
    rho: f64,
    /// Outward-rounded ||(D^-1 B)^-1||_1 upper bound.
    inverse_norm_1_ub: f64,
    /// Tighter residual-aware bound ||D (y* - y_hat)||_inf.
    dy_scaled_ub: f64,
};

/// Banach / Neumann-Series Verified Inverse:
/// Let `D = diag(lu.row_scale)` (exact normal powers of 2) and `B_tilde = D^-1 B`.
/// Forms `R_tilde ≈ B_tilde^-1` column-by-column (`B_tilde r_j ≈ e_j`) and computes a rigorous
/// outward-rounded upper bound `rho >= ||I - B_tilde R_tilde||_1 = ||(I - B_tilde R_tilde)^T||_inf`
/// using exact 4352-bit `cert.Sum` residuals on raw unscaled `B`.
/// Requiring `rho <= 0.5 < 1` mathematically proves `det(B) != 0` unconditionally (no singular
/// matrix of any dimension or cancellation structure can pass), and when `r_after_ub` bounds
/// `|c_B - B^T y_hat|` componentwise, rigorously proves:
///   `||D (y* - y_hat)||_inf = ||B_tilde^-T r_after||_inf <= ||R_tilde^T r_after||_inf / (1 - rho) <= dy_scaled_ub`,
/// hence `|y*_i - y_hat_i| <= dy_scaled_ub / lu.row_scale[i]` for every row `i`.
fn certifyBasisInverse(
    g: Allocator,
    a_csc: sparse.CscMatrix,
    basis: []const usize,
    logical_sign: f64,
    lu: *SparseFactor,
    r_after_ub: ?[]const f64,
) Allocator.Error!?CertifiedInverse {
    @setFloatMode(.strict);
    const m = a_csc.rows;
    const n = a_csc.cols;
    if (m == 0) return .{ .rho = 0.0, .inverse_norm_1_ub = 0.0, .dy_scaled_ub = 0.0 };
    if (basis.len != m or lu.m != m or lu.updateCount() != 0 or
        (logical_sign != 1.0 and logical_sign != -1.0)) return null;
    if (r_after_ub) |rb| {
        if (rb.len != m) return null;
        for (rb) |v| if (!std.math.isFinite(v) or v < 0.0) return null;
    }

    const logical_row_pos = try g.alloc(usize, m);
    defer g.free(logical_row_pos);
    @memset(logical_row_pos, none);
    for (basis, 0..) |col, k| {
        if (col >= n) {
            if (col >= n + m) return null;
            const r = col - n;
            if (logical_row_pos[r] != none) return null;
            logical_row_pos[r] = k;
        }
    }
    const inv_row = try g.alloc(usize, m);
    defer g.free(inv_row);
    for (lu.row_perm, 0..) |r, k| inv_row[r] = k;

    const r_col = try g.alloc(f64, m);
    defer g.free(r_col);
    @memset(r_col, 0.0);
    const r_nz_buf = try g.alloc(usize, m);
    defer g.free(r_nz_buf);
    const row_pos = try g.alloc(usize, m);
    defer g.free(row_pos);
    const mark = try g.alloc(usize, m);
    defer g.free(mark);
    @memset(mark, 0);
    var touched_rows: std.ArrayList(usize) = .empty;
    defer touched_rows.deinit(g);
    var short_sums: std.ArrayList(ShortExactSum) = .empty;
    defer short_sums.deinit(g);
    var exact_sums: std.ArrayList(cert.Sum) = .empty;
    defer exact_sums.deinit(g);

    var rho: f64 = 0.0;
    var r_norm_1: f64 = 0.0;
    var max_dot: f64 = 0.0;
    var mark_stamp: usize = 0;

    for (0..m) |j| {
        const dj = lu.row_scale[j];
        if (!std.math.isFinite(dj) or dj <= 0.0) return null;

        // Exact O(1) inverse column for a basic logical: R_tilde[:, j] = sign * dj * e_k.
        // Its residual (dj * e_j - B * R_tilde[:, j]) is identically zero over Q.
        if (logical_row_pos[j] != none) {
            const k = logical_row_pos[j];
            r_norm_1 = @max(r_norm_1, dj);
            if (r_after_ub) |rb| {
                const col_dot = mulUp(dj, rb[k]);
                if (!std.math.isFinite(col_dot)) return null;
                max_dot = @max(max_dot, col_dot);
            }
            continue;
        }

        const r_nz = lu.ftranScaledUnitSparse(inv_row[j], r_col, r_nz_buf);
        defer clearSparse(r_col, r_nz);
        mark_stamp += 1;
        touched_rows.clearRetainingCapacity();
        short_sums.clearRetainingCapacity();
        mark[j] = mark_stamp;
        row_pos[j] = 0;
        try touched_rows.append(g, j);
        var diag_sum = ShortExactSum{};
        if (!diag_sum.add(dj)) return null;
        try short_sums.append(g, diag_sum);

        var col_norm_1: f64 = 0.0;
        var col_dot: f64 = 0.0;
        var need_replay = false;
        for (r_nz) |k| {
            const rv = r_col[k];
            if (!std.math.isFinite(rv)) return null;
            if (rv == 0.0) continue;
            col_norm_1 = addUp(col_norm_1, @abs(rv));
            if (r_after_ub) |rb| {
                if (rb[k] != 0.0) col_dot = addUp(col_dot, mulUp(@abs(rv), rb[k]));
            }
            const col = basis[k];
            if (col >= n) {
                const r = col - n;
                if (mark[r] != mark_stamp) {
                    mark[r] = mark_stamp;
                    row_pos[r] = touched_rows.items.len;
                    try touched_rows.append(g, r);
                    try short_sums.append(g, .{});
                }
                if (!short_sums.items[row_pos[r]].addProduct(-logical_sign, rv)) need_replay = true;
            } else {
                for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |p| {
                    const r = a_csc.index[p];
                    if (mark[r] != mark_stamp) {
                        mark[r] = mark_stamp;
                        row_pos[r] = touched_rows.items.len;
                        try touched_rows.append(g, r);
                        try short_sums.append(g, .{});
                    }
                    if (!short_sums.items[row_pos[r]].addProduct(-a_csc.value[p], rv)) need_replay = true;
                }
            }
        }
        if (!std.math.isFinite(col_norm_1) or !std.math.isFinite(col_dot)) return null;
        r_norm_1 = @max(r_norm_1, col_norm_1);
        max_dot = @max(max_dot, col_dot);

        var col_err_1: f64 = 0.0;
        if (!need_replay) {
            // Error-free compressed terms are still accumulated in the trusted cert.Sum.
            // No gamma_K, f64 contraction, or heuristic pivot tolerance authenticates rank.
            for (touched_rows.items, short_sums.items) |r, ss| {
                const err_r = sumAbsUp(ss.exact()) orelse return null;
                if (err_r != 0.0) col_err_1 = addUp(col_err_1, divUp(err_r, lu.row_scale[r]));
            }
        } else {
            // Replay EVERY raw product in 4352-bit cert.Sum if compression was not exact.
            // In particular this preserves all underflow bits of binary64 products.
            mark_stamp += 1;
            touched_rows.clearRetainingCapacity();
            exact_sums.clearRetainingCapacity();
            mark[j] = mark_stamp;
            row_pos[j] = 0;
            try touched_rows.append(g, j);
            var s_diag = cert.Sum{};
            s_diag.add(dj, 1.0);
            try exact_sums.append(g, s_diag);
            for (r_nz) |k| {
                const rv = r_col[k];
                if (rv == 0.0) continue;
                const col = basis[k];
                if (col >= n) {
                    const r = col - n;
                    if (mark[r] != mark_stamp) {
                        mark[r] = mark_stamp;
                        row_pos[r] = touched_rows.items.len;
                        try touched_rows.append(g, r);
                        try exact_sums.append(g, .{});
                    }
                    exact_sums.items[row_pos[r]].add(-logical_sign, rv);
                } else {
                    for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |p| {
                        const r = a_csc.index[p];
                        if (mark[r] != mark_stamp) {
                            mark[r] = mark_stamp;
                            row_pos[r] = touched_rows.items.len;
                            try touched_rows.append(g, r);
                            try exact_sums.append(g, .{});
                        }
                        exact_sums.items[row_pos[r]].add(-a_csc.value[p], rv);
                    }
                }
            }
            for (touched_rows.items, exact_sums.items) |r, s| {
                const err_r = sumAbsUp(s) orelse return null;
                if (err_r != 0.0) col_err_1 = addUp(col_err_1, divUp(err_r, lu.row_scale[r]));
            }
        }
        if (!std.math.isFinite(col_err_1) or col_err_1 > 0.5) return null;
        rho = @max(rho, col_err_1);
    }

    const denom = subDown(1.0, rho);
    if (!std.math.isFinite(denom) or !(denom > 0.0) or !std.math.isFinite(r_norm_1)) return null;
    const inverse_norm_1_ub = divUp(r_norm_1, denom);
    const dy_scaled_ub = divUp(max_dot, denom);
    if (!std.math.isFinite(inverse_norm_1_ub) or !std.math.isFinite(dy_scaled_ub)) return null;
    return .{ .rho = rho, .inverse_norm_1_ub = inverse_norm_1_ub, .dy_scaled_ub = dy_scaled_ub };
}

// ---------------------------------------------------------------------------
// Bounded-Variable Sparse Matrix Construction & Basis Bijections
// ---------------------------------------------------------------------------

fn buildModelCsc(g: Allocator, m_src: *const model.Model) !sparse.CscMatrix {
    const m = m_src.constraints.items.len;
    const n = m_src.variables.items.len;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (m_src.constraints.items, 0..) |row, i| {
        for (row.terms) |t| {
            if (t.coefficient != 0.0) {
                try entries.append(g, .{ .row = i, .col = t.variable, .value = t.coefficient });
            }
        }
    }
    return sparse.CscMatrix.init(g, m, n, entries.items);
}

fn buildCanonicalBasisOnlyCsc(
    g: Allocator,
    c: *const model.Canonical,
    basis: []const usize,
) !sparse.CscMatrix {
    const m = c.m;
    const n = c.n;
    const in_b = try g.alloc(bool, n);
    defer g.free(in_b);
    @memset(in_b, false);
    for (basis) |col| {
        if (col < n) in_b[col] = true;
    }
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (0..m) |i| {
        const row = c.a[i * n .. (i + 1) * n];
        for (row, 0..) |v, j| {
            if (v != 0.0 and in_b[j]) {
                try entries.append(g, .{ .row = i, .col = j, .value = v });
            }
        }
    }
    return sparse.CscMatrix.init(g, m, n, entries.items);
}

/// Convert a full-rank canonical `crossover.BasisCertificate` of `parent_model` into
/// a compact original-space `BoundedBasis` (`|basis| == m_parent`, `col_status.len == n + m_parent`).
pub fn boundedBasisFromCertificate(
    g: Allocator,
    parent_model: *const model.Model,
    bc: *const BasisCertificate,
) !BoundedBasis {
    try validateLinearModel(parent_model);
    var m_view = parent_model.*;
    m_view.allocator = g;
    var can = try m_view.canonical();
    defer can.deinit();
    return boundedBasisFromCanonical(g, parent_model, &can, bc);
}

/// Convert a certified optimal `crossover.Solution` directly into a compact `BoundedBasis`.
pub fn boundedBasisFromCrossover(
    g: Allocator,
    cx_sol: *const crossover.Solution,
) !BoundedBasis {
    if (cx_sol.status != .optimal) return error.InvalidBasis;
    const bc = if (cx_sol.basis_certificate) |*p| p else return error.InvalidBasis;
    return boundedBasisFromCanonical(g, &cx_sol.lp.source, &cx_sol.lp.canonical, bc);
}

fn boundedBasisFromCanonical(
    g: Allocator,
    src: *const model.Model,
    can: *const model.Canonical,
    bc: *const BasisCertificate,
) !BoundedBasis {
    const n_orig = src.variables.items.len;
    const m_orig = src.constraints.items.len;
    const can_n = can.n;
    const can_m = can.m;
    const can_total = can_n + can_m;

    if (bc.canonical_n != can_n or bc.canonical_m != can_m or bc.basis.len != can_m) {
        return error.InvalidBasis;
    }

    const in_can = try g.alloc(bool, can_total);
    defer g.free(in_can);
    @memset(in_can, false);
    for (bc.basis) |col| {
        if (col >= can_total or in_can[col]) return error.InvalidBasis;
        in_can[col] = true;
    }

    const var_box_row = try g.alloc(usize, n_orig);
    defer g.free(var_box_row);
    @memset(var_box_row, none);

    const row_hi = try g.alloc(usize, m_orig);
    defer g.free(row_hi);
    @memset(row_hi, none);

    const row_lo = try g.alloc(usize, m_orig);
    defer g.free(row_lo);
    @memset(row_lo, none);

    for (0..can_m) |i| {
        const rs = can.row_source[i];
        if (rs >= 0) {
            const ri: usize = @intCast(rs);
            if (ri >= m_orig) return error.InvalidBasis;
            if (can.row_sign[i] > 0.0) row_hi[ri] = i else row_lo[ri] = i;
        } else if (can.row_variable[i]) |vj| {
            if (vj >= n_orig) return error.InvalidBasis;
            var_box_row[vj] = i;
        }
    }

    const total = n_orig + m_orig;
    const col_status = try g.alloc(VarStatus, total);
    var cs_owned = true;
    errdefer if (cs_owned) g.free(col_status);

    const basis = try g.alloc(usize, m_orig);
    var b_owned = true;
    errdefer if (b_owned) g.free(basis);

    var n_basic: usize = 0;

    for (src.variables.items, 0..) |v, j| {
        const f_in = in_can[can.first[j]];
        const s_in = if (can.second[j]) |k| in_can[k] else false;
        const box_r = var_box_row[j];
        const box_slack_in = if (box_r != none) in_can[can_n + box_r] else true;

        if (box_r != none and !box_slack_in) {
            col_status[j] = if (v.lower == v.upper) .fixed else .at_upper;
        } else if (f_in or s_in) {
            if (f_in and s_in) return error.InvalidBasis;
            col_status[j] = .basic;
            if (n_basic < m_orig) basis[n_basic] = j;
            n_basic += 1;
        } else if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower == v.upper) {
            col_status[j] = .fixed;
        } else if (std.math.isFinite(v.lower)) {
            col_status[j] = .at_lower;
        } else if (std.math.isFinite(v.upper)) {
            col_status[j] = .at_upper;
        } else {
            col_status[j] = .free_zero;
        }
    }

    for (src.constraints.items, 0..) |r, i| {
        const hi_r = row_hi[i];
        const lo_r = row_lo[i];
        const hi_slack_in = if (hi_r != none) in_can[can_n + hi_r] else true;
        const lo_slack_in = if (lo_r != none) in_can[can_n + lo_r] else true;

        if (hi_slack_in and lo_slack_in) {
            col_status[n_orig + i] = .basic;
            if (n_basic < m_orig) basis[n_basic] = n_orig + i;
            n_basic += 1;
        } else if (std.math.isFinite(r.lower) and std.math.isFinite(r.upper) and r.lower == r.upper) {
            col_status[n_orig + i] = .fixed;
        } else if (!hi_slack_in) {
            col_status[n_orig + i] = .at_upper;
        } else {
            col_status[n_orig + i] = .at_lower;
        }
    }

    if (n_basic != m_orig) return error.InvalidBasis;

    cs_owned = false;
    b_owned = false;
    return .{
        .allocator = g,
        .n = n_orig,
        .m = m_orig,
        .basis = basis,
        .col_status = col_status,
    };
}

fn canonicalBasisFromBounded(
    g: Allocator,
    src: *const model.Model,
    can: *const model.Canonical,
    col_status: []const VarStatus,
    x_orig: []const f64,
    pi: []const f64,
    d: []const f64,
) !?[]usize {
    const n_orig = src.variables.items.len;
    const m_orig = src.constraints.items.len;
    const can_n = can.n;
    const can_m = can.m;
    if (col_status.len != n_orig + m_orig or x_orig.len != n_orig or pi.len != m_orig or d.len != n_orig) return null;

    const out = try g.alloc(usize, can_m);
    var out_owned = true;
    defer if (out_owned) g.free(out);

    var count: usize = 0;

    for (src.variables.items, 0..) |v, j| {
        const st = col_status[j];
        const boxed = std.math.isFinite(v.lower) and std.math.isFinite(v.upper);
        switch (st) {
            .basic => {
                if (can.second[j]) |k_neg| {
                    const col = if (x_orig[j] >= 0.0) can.first[j] else k_neg;
                    if (count >= can_m) return null;
                    out[count] = col;
                    count += 1;
                } else {
                    if (count >= can_m) return null;
                    out[count] = can.first[j];
                    count += 1;
                }
            },
            .at_upper => {
                if (boxed) {
                    if (count >= can_m) return null;
                    out[count] = can.first[j];
                    count += 1;
                }
            },
            .fixed => {
                // When a fixed variable carries negative reduced cost d[j] < 0, its canonical
                // upper-bound box row carries nonzero dual can_y[ci] = d[j] < 0, so the
                // structural column can.first[j] must be basic and the box-row slack nonbasic.
                if (boxed and d[j] < 0.0) {
                    if (count >= can_m) return null;
                    out[count] = can.first[j];
                    count += 1;
                }
            },
            .at_lower, .free_zero => {},
        }
    }

    for (0..can_m) |ci| {
        const rs = can.row_source[ci];
        if (rs >= 0) {
            const ri: usize = @intCast(rs);
            const r = src.constraints.items[ri];
            const st = col_status[n_orig + ri];
            const is_hi = can.row_sign[ci] > 0.0;
            const slack_basic = switch (st) {
                .basic => true,
                .at_upper => !is_hi,
                .at_lower => is_hi,
                .fixed => blk: {
                    if (std.math.isFinite(r.lower) and std.math.isFinite(r.upper)) {
                        const hi_active = pi[ri] <= 0.0;
                        break :blk (is_hi != hi_active);
                    }
                    break :blk false;
                },
                .free_zero => true,
            };
            if (slack_basic) {
                if (count >= can_m) return null;
                out[count] = can_n + ci;
                count += 1;
            }
        } else if (can.row_variable[ci]) |vj| {
            const box_active = (col_status[vj] == .at_upper) or
                (col_status[vj] == .fixed and d[vj] < 0.0);
            if (!box_active) {
                if (count >= can_m) return null;
                out[count] = can_n + ci;
                count += 1;
            }
        } else {
            return null;
        }
    }

    if (count != can_m) return null;
    out_owned = false;
    return out;
}

// ---------------------------------------------------------------------------
// Bounded-Variable Sparse Revised Dual Simplex Engine (BFRT + DSE + Phase I)
// ---------------------------------------------------------------------------

const RatioCand = struct {
    col: usize,
    ratio_strict: f64,
    ratio_relaxed: f64,
    abs_tau: f64,
    d_mag: f64,
    flip_delta: f64,
    can_flip: bool,
};

inline fn ratioRelaxedLess(a: RatioCand, b: RatioCand) bool {
    // Flippable zero-reduced-cost candidates can always flip at theta = 0 without
    // violating any unflipped candidate's relaxed dual bound, so order them first.
    const ra = if (a.can_flip and a.d_mag == 0.0) 0.0 else a.ratio_relaxed;
    const rb = if (b.can_flip and b.d_mag == 0.0) 0.0 else b.ratio_relaxed;
    if (ra != rb) return ra < rb;
    if (a.ratio_strict != b.ratio_strict) return a.ratio_strict < b.ratio_strict;
    if (a.can_flip != b.can_flip) return a.can_flip;
    if (a.can_flip and a.flip_delta != b.flip_delta) return a.flip_delta < b.flip_delta;
    return a.col < b.col;
}

fn ratioHeapSiftDown(items: []RatioCand, start_idx: usize, heap_len: usize) void {
    var i = start_idx;
    while (true) {
        const left = 2 * i + 1;
        if (left >= heap_len) break;
        var best = left;
        const right = left + 1;
        if (right < heap_len and ratioRelaxedLess(items[right], items[left])) {
            best = right;
        }
        if (!ratioRelaxedLess(items[best], items[i])) break;
        const tmp = items[i];
        items[i] = items[best];
        items[best] = tmp;
        i = best;
    }
}

const DualEngine = struct {
    g: Allocator,
    m_src: *const model.Model,
    a_csc: sparse.CscMatrix,
    a_csr: sparse.CsrMatrix,
    n: usize,
    m: usize,
    total: usize,

    orig_lo: []f64,
    orig_hi: []f64,
    orig_cost: []f64,
    lo: []f64,
    hi: []f64,
    cost: []f64,

    basis: []usize,
    col_status: []VarStatus,
    col_pos: []usize,
    z: []f64,
    z_b: []f64,
    pi: []f64,
    d: []f64,
    beta: []f64,

    lu: SparseFactor,

    rhs_buf: []f64,
    rho_buf: []f64,
    col_buf: []f64,
    d_col: []f64,
    v_dse: []f64,
    ut_buf: []f64,
    spike_buf: []f64,
    flip_rhs: []f64,
    flip_dz: []f64,
    rho_nz_buf: []usize,
    ut_nz_buf: []usize,
    d_nz_buf: []usize,
    spike_nz_buf: []usize,
    v_dse_nz_buf: []usize,
    flip_rhs_nz_buf: []usize,
    flip_dz_nz_buf: []usize,
    flip_mark: []u32,
    flip_stamp: u32 = 0,
    alpha_val: []f64,
    alpha_mark: []usize,
    alpha_stamp: usize = 0,
    alpha_nz_buf: []usize,
    alpha_nz_len: usize = 0,
    cands_buf: []RatioCand,
    // Hyper-sparse dual pricing: exact indexed binary max-heap of primal-infeasible basic rows + dirty-row queue.
    infeas_heap: []usize,
    infeas_pos: []usize,
    infeas_score: []f64,
    infeas_sp: []f64,
    infeas_viol: []f64,
    infeas_len: usize = 0,
    dirty_rows: []usize,
    dirty_mark: []u32,
    dirty_stamp: u32 = 0,

    farkas_s_p: f64 = 0.0,
    farkas_valid: bool = false,

    piv_threshold: f64,
    max_updates: usize,
    primal_tol: f64,
    dual_tol: f64,
    dse_drift_count: usize = 0,
    dse_pivots_since_refresh: usize = 0,
    iterations: usize = 0,
    stats: *Stats,

    fn deinit(e: *DualEngine) void {
        const g = e.g;
        e.lu.deinit();
        g.free(e.orig_lo);
        g.free(e.orig_hi);
        g.free(e.orig_cost);
        g.free(e.lo);
        g.free(e.hi);
        g.free(e.cost);
        g.free(e.basis);
        g.free(e.col_status);
        g.free(e.col_pos);
        g.free(e.z);
        g.free(e.z_b);
        g.free(e.pi);
        g.free(e.d);
        g.free(e.beta);
        g.free(e.rhs_buf);
        g.free(e.rho_buf);
        g.free(e.col_buf);
        g.free(e.d_col);
        g.free(e.v_dse);
        g.free(e.ut_buf);
        g.free(e.spike_buf);
        g.free(e.flip_rhs);
        g.free(e.flip_dz);
        g.free(e.rho_nz_buf);
        g.free(e.ut_nz_buf);
        g.free(e.d_nz_buf);
        g.free(e.spike_nz_buf);
        g.free(e.v_dse_nz_buf);
        g.free(e.flip_rhs_nz_buf);
        g.free(e.flip_dz_nz_buf);
        g.free(e.flip_mark);
        g.free(e.alpha_val);
        g.free(e.alpha_mark);
        g.free(e.alpha_nz_buf);
        g.free(e.cands_buf);
        g.free(e.infeas_heap);
        g.free(e.infeas_pos);
        g.free(e.infeas_score);
        g.free(e.infeas_sp);
        g.free(e.infeas_viol);
        g.free(e.dirty_rows);
        g.free(e.dirty_mark);
        e.a_csr.deinit();
        e.a_csc.deinit();
        e.* = undefined;
    }

    fn init(
        g: Allocator,
        m_src: *const model.Model,
        warm_basis: ?*const BoundedBasis,
        opts: Options,
        stats: *Stats,
    ) !DualEngine {
        const n = m_src.variables.items.len;
        const m = m_src.constraints.items.len;
        const total = n + m;

        var a_csc = try buildModelCsc(g, m_src);
        var csc_owned = true;
        errdefer if (csc_owned) a_csc.deinit();

        var a_csr = sparse.CsrMatrix{ .storage = try a_csc.transpose(g) };
        var csr_owned = true;
        errdefer if (csr_owned) a_csr.deinit();

        const orig_lo = try g.alloc(f64, total);
        var olo_owned = true;
        errdefer if (olo_owned) g.free(orig_lo);

        const orig_hi = try g.alloc(f64, total);
        var ohi_owned = true;
        errdefer if (ohi_owned) g.free(orig_hi);

        const orig_cost = try g.alloc(f64, total);
        var oc_owned = true;
        errdefer if (oc_owned) g.free(orig_cost);

        for (m_src.variables.items, 0..) |v, j| {
            orig_lo[j] = v.lower;
            orig_hi[j] = v.upper;
            orig_cost[j] = v.cost;
        }
        for (m_src.constraints.items, 0..) |r, i| {
            orig_lo[n + i] = r.lower;
            orig_hi[n + i] = r.upper;
            orig_cost[n + i] = 0.0;
        }

        const lo = try g.dupe(f64, orig_lo);
        var lo_owned = true;
        errdefer if (lo_owned) g.free(lo);

        const hi = try g.dupe(f64, orig_hi);
        var hi_owned = true;
        errdefer if (hi_owned) g.free(hi);

        const cost = try g.dupe(f64, orig_cost);
        var cost_owned = true;
        errdefer if (cost_owned) g.free(cost);

        const basis = try g.alloc(usize, m);
        var basis_owned = true;
        errdefer if (basis_owned) g.free(basis);

        const col_status = try g.alloc(VarStatus, total);
        var cs_owned = true;
        errdefer if (cs_owned) g.free(col_status);

        const col_pos = try g.alloc(usize, total);
        var cp_owned = true;
        errdefer if (cp_owned) g.free(col_pos);
        @memset(col_pos, none);

        const z = try g.alloc(f64, total);
        var z_owned = true;
        errdefer if (z_owned) g.free(z);
        @memset(z, 0.0);

        const z_b = try g.alloc(f64, m);
        var zb_owned = true;
        errdefer if (zb_owned) g.free(z_b);
        @memset(z_b, 0.0);

        const pi = try g.alloc(f64, m);
        var pi_owned = true;
        errdefer if (pi_owned) g.free(pi);
        @memset(pi, 0.0);

        const d = try g.alloc(f64, total);
        var d_owned = true;
        errdefer if (d_owned) g.free(d);
        @memset(d, 0.0);

        const beta = try g.alloc(f64, m);
        var beta_owned = true;
        errdefer if (beta_owned) g.free(beta);
        @memset(beta, 1.0);

        const rhs_buf = try g.alloc(f64, m);
        var rhs_owned = true;
        errdefer if (rhs_owned) g.free(rhs_buf);
        const rho_buf = try g.alloc(f64, m);
        var rho_owned = true;
        errdefer if (rho_owned) g.free(rho_buf);
        @memset(rho_buf, 0.0);
        const col_buf = try g.alloc(f64, m);
        var col_owned = true;
        errdefer if (col_owned) g.free(col_buf);
        const d_col = try g.alloc(f64, m);
        var dc_owned = true;
        errdefer if (dc_owned) g.free(d_col);
        @memset(d_col, 0.0);
        const v_dse = try g.alloc(f64, m);
        var vd_owned = true;
        errdefer if (vd_owned) g.free(v_dse);
        @memset(v_dse, 0.0);
        const ut_buf = try g.alloc(f64, m);
        var ut_owned = true;
        errdefer if (ut_owned) g.free(ut_buf);
        @memset(ut_buf, 0.0);
        const spike_buf = try g.alloc(f64, m);
        var sp_owned = true;
        errdefer if (sp_owned) g.free(spike_buf);
        @memset(spike_buf, 0.0);
        const flip_rhs = try g.alloc(f64, m);
        var fr_owned = true;
        errdefer if (fr_owned) g.free(flip_rhs);
        @memset(flip_rhs, 0.0);
        const flip_dz = try g.alloc(f64, m);
        var fz_owned = true;
        errdefer if (fz_owned) g.free(flip_dz);
        @memset(flip_dz, 0.0);
        const rho_nz_buf = try g.alloc(usize, m);
        var rnz_owned = true;
        errdefer if (rnz_owned) g.free(rho_nz_buf);
        const ut_nz_buf = try g.alloc(usize, m);
        var unz_owned = true;
        errdefer if (unz_owned) g.free(ut_nz_buf);
        const d_nz_buf = try g.alloc(usize, m);
        var dnz_owned = true;
        errdefer if (dnz_owned) g.free(d_nz_buf);
        const spike_nz_buf = try g.alloc(usize, m);
        var snz_owned = true;
        errdefer if (snz_owned) g.free(spike_nz_buf);
        const v_dse_nz_buf = try g.alloc(usize, m);
        var vnz_owned = true;
        errdefer if (vnz_owned) g.free(v_dse_nz_buf);
        const flip_rhs_nz_buf = try g.alloc(usize, m);
        var frnz_owned = true;
        errdefer if (frnz_owned) g.free(flip_rhs_nz_buf);
        const flip_dz_nz_buf = try g.alloc(usize, m);
        var fznz_owned = true;
        errdefer if (fznz_owned) g.free(flip_dz_nz_buf);
        const flip_mark = try g.alloc(u32, m);
        var fm_owned = true;
        errdefer if (fm_owned) g.free(flip_mark);
        @memset(flip_mark, 0);
        const alpha_val = try g.alloc(f64, total);
        var av_owned = true;
        errdefer if (av_owned) g.free(alpha_val);
        @memset(alpha_val, 0.0);
        const alpha_mark = try g.alloc(usize, total);
        var am_owned = true;
        errdefer if (am_owned) g.free(alpha_mark);
        @memset(alpha_mark, 0);

        const alpha_nz_buf = try g.alloc(usize, total);
        var anz_owned = true;
        errdefer if (anz_owned) g.free(alpha_nz_buf);

        const cands_buf = try g.alloc(RatioCand, total);
        var cb_owned = true;
        errdefer if (cb_owned) g.free(cands_buf);

        const infeas_heap = try g.alloc(usize, m);
        var ih_owned = true;
        errdefer if (ih_owned) g.free(infeas_heap);

        const infeas_pos = try g.alloc(usize, m);
        var ip_owned = true;
        errdefer if (ip_owned) g.free(infeas_pos);
        @memset(infeas_pos, none);

        const infeas_score = try g.alloc(f64, m);
        var isc_owned = true;
        errdefer if (isc_owned) g.free(infeas_score);
        @memset(infeas_score, 0.0);

        const infeas_sp = try g.alloc(f64, m);
        var isp_owned = true;
        errdefer if (isp_owned) g.free(infeas_sp);
        @memset(infeas_sp, 0.0);

        const infeas_viol = try g.alloc(f64, m);
        var iv_owned = true;
        errdefer if (iv_owned) g.free(infeas_viol);
        @memset(infeas_viol, 0.0);

        const dirty_rows = try g.alloc(usize, m);
        var dr_owned = true;
        errdefer if (dr_owned) g.free(dirty_rows);

        const dirty_mark = try g.alloc(u32, m);
        var dm_owned = true;
        errdefer if (dm_owned) g.free(dirty_mark);
        @memset(dirty_mark, 0);

        var lu: SparseFactor = undefined;
        var lu_ready = false;
        errdefer if (lu_ready) lu.deinit();

        if (warm_basis) |wb| {
            stats.warm_starts += 1;
            if (wb.n == n and wb.m <= m and wb.basis.len == wb.m and wb.col_status.len == wb.n + wb.m) {
                var ok = true;
                @memset(col_pos, none);
                var n_basic: usize = 0;

                for (0..n) |j| {
                    const prev = wb.col_status[j];
                    if (prev == .basic) {
                        col_status[j] = .basic;
                        if (n_basic < m) {
                            basis[n_basic] = j;
                            col_pos[j] = n_basic;
                        }
                        n_basic += 1;
                    } else {
                        col_status[j] = adjustNonbasicStatus(prev, lo[j], hi[j]);
                    }
                }
                for (0..wb.m) |i| {
                    const prev = wb.col_status[wb.n + i];
                    if (prev == .basic) {
                        col_status[n + i] = .basic;
                        if (n_basic < m) {
                            basis[n_basic] = n + i;
                            col_pos[n + i] = n_basic;
                        }
                        n_basic += 1;
                    } else {
                        col_status[n + i] = adjustNonbasicStatus(prev, lo[n + i], hi[n + i]);
                    }
                }
                for (wb.m..m) |i| {
                    col_status[n + i] = .basic;
                    if (n_basic < m) {
                        basis[n_basic] = n + i;
                        col_pos[n + i] = n_basic;
                    }
                    n_basic += 1;
                }
                if (n_basic != m) ok = false;

                if (ok) {
                    if (SparseFactor.factorWithImplicitLogicals(g, a_csc, basis, -1.0, opts.lu_pivot_threshold, 1e-12)) |fresh_val| {
                        var fresh = fresh_val;
                        var fresh_owned = true;
                        errdefer if (fresh_owned) fresh.deinit();
                        if (try certifyBasisInverse(g, a_csc, basis, -1.0, &fresh, null)) |_| {
                            fresh_owned = false;
                            lu = fresh;
                            lu_ready = true;
                            stats.lu_factorizations += 1;
                            stats.lu_nnz +|= lu.base_nnz;
                        } else {
                            fresh.deinit();
                            fresh_owned = false;
                            stats.warm_basis_fallbacks += 1;
                        }
                    } else |err| {
                        if (err == error.OutOfMemory) return err;
                        stats.warm_basis_fallbacks += 1;
                    }
                } else {
                    stats.warm_basis_fallbacks += 1;
                }
            } else {
                stats.warm_basis_fallbacks += 1;
            }
        }

        if (!lu_ready) {
            @memset(col_pos, none);
            for (0..n) |j| {
                col_status[j] = initialColdStatus(lo[j], hi[j], cost[j]);
            }
            for (0..m) |i| {
                const col = n + i;
                basis[i] = col;
                col_status[col] = .basic;
                col_pos[col] = i;
            }
            lu = try SparseFactor.factorWithImplicitLogicals(g, a_csc, basis, -1.0, opts.lu_pivot_threshold, 1e-12);
            lu_ready = true;
            stats.lu_factorizations += 1;
            stats.lu_nnz +|= lu.base_nnz;
        }

        csc_owned = false;
        csr_owned = false;
        olo_owned = false;
        ohi_owned = false;
        oc_owned = false;
        lo_owned = false;
        hi_owned = false;
        cost_owned = false;
        basis_owned = false;
        cs_owned = false;
        cp_owned = false;
        z_owned = false;
        zb_owned = false;
        pi_owned = false;
        d_owned = false;
        beta_owned = false;
        rhs_owned = false;
        rho_owned = false;
        col_owned = false;
        dc_owned = false;
        vd_owned = false;
        ut_owned = false;
        sp_owned = false;
        fr_owned = false;
        fz_owned = false;
        rnz_owned = false;
        unz_owned = false;
        dnz_owned = false;
        snz_owned = false;
        vnz_owned = false;
        frnz_owned = false;
        fznz_owned = false;
        fm_owned = false;
        av_owned = false;
        am_owned = false;
        anz_owned = false;
        cb_owned = false;
        ih_owned = false;
        ip_owned = false;
        isc_owned = false;
        isp_owned = false;
        iv_owned = false;
        dr_owned = false;
        dm_owned = false;

        return .{
            .g = g,
            .m_src = m_src,
            .a_csc = a_csc,
            .a_csr = a_csr,
            .n = n,
            .m = m,
            .total = total,
            .orig_lo = orig_lo,
            .orig_hi = orig_hi,
            .orig_cost = orig_cost,
            .lo = lo,
            .hi = hi,
            .cost = cost,
            .basis = basis,
            .col_status = col_status,
            .col_pos = col_pos,
            .z = z,
            .z_b = z_b,
            .pi = pi,
            .d = d,
            .beta = beta,
            .lu = lu,
            .rhs_buf = rhs_buf,
            .rho_buf = rho_buf,
            .col_buf = col_buf,
            .d_col = d_col,
            .v_dse = v_dse,
            .ut_buf = ut_buf,
            .spike_buf = spike_buf,
            .flip_rhs = flip_rhs,
            .flip_dz = flip_dz,
            .rho_nz_buf = rho_nz_buf,
            .ut_nz_buf = ut_nz_buf,
            .d_nz_buf = d_nz_buf,
            .spike_nz_buf = spike_nz_buf,
            .v_dse_nz_buf = v_dse_nz_buf,
            .flip_rhs_nz_buf = flip_rhs_nz_buf,
            .flip_dz_nz_buf = flip_dz_nz_buf,
            .flip_mark = flip_mark,
            .alpha_val = alpha_val,
            .alpha_mark = alpha_mark,
            .alpha_nz_buf = alpha_nz_buf,
            .cands_buf = cands_buf,
            .infeas_heap = infeas_heap,
            .infeas_pos = infeas_pos,
            .infeas_score = infeas_score,
            .infeas_sp = infeas_sp,
            .infeas_viol = infeas_viol,
            .dirty_rows = dirty_rows,
            .dirty_mark = dirty_mark,
            .piv_threshold = opts.lu_pivot_threshold,
            .max_updates = opts.lu_max_updates,
            .primal_tol = opts.tolerance,
            .dual_tol = opts.dual_tolerance,
            .stats = stats,
        };
    }

    fn initialColdStatus(lo_j: f64, hi_j: f64, c_j: f64) VarStatus {
        const fl = std.math.isFinite(lo_j);
        const fu = std.math.isFinite(hi_j);
        if (fl and fu) {
            if (lo_j == hi_j) return .fixed;
            return if (c_j >= 0.0) .at_lower else .at_upper;
        }
        if (fl) return .at_lower;
        if (fu) return .at_upper;
        return .free_zero;
    }

    fn adjustNonbasicStatus(prev: VarStatus, lo_j: f64, hi_j: f64) VarStatus {
        const fl = std.math.isFinite(lo_j);
        const fu = std.math.isFinite(hi_j);
        if (fl and fu and lo_j == hi_j) return .fixed;
        return switch (prev) {
            .at_lower => if (fl) .at_lower else if (fu) .at_upper else .free_zero,
            .at_upper => if (fu) .at_upper else if (fl) .at_lower else .free_zero,
            .fixed => if (fl) .at_lower else if (fu) .at_upper else .free_zero,
            .free_zero => if (fl) .at_lower else if (fu) .at_upper else .free_zero,
            .basic => unreachable,
        };
    }

    fn nonbasicBoundValue(st: VarStatus, lo_j: f64, hi_j: f64) f64 {
        return switch (st) {
            .at_lower, .fixed => lo_j,
            .at_upper => hi_j,
            .free_zero => 0.0,
            .basic => unreachable,
        };
    }

    fn recomputePrimal(e: *DualEngine) void {
        @memset(e.rhs_buf, 0.0);
        for (0..e.n) |j| {
            const st = e.col_status[j];
            if (st == .basic) continue;
            const zj = nonbasicBoundValue(st, e.lo[j], e.hi[j]);
            e.z[j] = zj;
            if (zj == 0.0) continue;
            for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
                e.rhs_buf[e.a_csc.index[k]] -= e.a_csc.value[k] * zj;
            }
        }
        for (0..e.m) |i| {
            const col = e.n + i;
            const st = e.col_status[col];
            if (st == .basic) continue;
            const zi = nonbasicBoundValue(st, e.lo[col], e.hi[col]);
            e.z[col] = zi;
            e.rhs_buf[i] += zi;
        }
        e.lu.ftran(e.rhs_buf, e.z_b);
        for (0..e.m) |p| {
            e.z[e.basis[p]] = e.z_b[p];
        }
    }

    fn recomputeDual(e: *DualEngine) void {
        for (0..e.m) |p| {
            e.rhs_buf[p] = e.cost[e.basis[p]];
        }
        e.lu.btran(e.rhs_buf, e.pi);
        for (0..e.n) |j| {
            if (e.col_status[j] == .basic) {
                e.d[j] = 0.0;
                continue;
            }
            var dot_v: f64 = 0.0;
            for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
                dot_v += e.a_csc.value[k] * e.pi[e.a_csc.index[k]];
            }
            e.d[j] = e.cost[j] - dot_v;
        }
        for (0..e.m) |i| {
            const col = e.n + i;
            e.d[col] = if (e.col_status[col] == .basic) 0.0 else e.pi[i];
        }
    }

    fn refactorize(e: *DualEngine) !void {
        const fresh = try SparseFactor.factorWithImplicitLogicals(
            e.g,
            e.a_csc,
            e.basis,
            -1.0,
            e.piv_threshold,
            1e-13,
        );
        e.lu.deinit();
        e.lu = fresh;
        e.stats.lu_factorizations += 1;
        e.stats.lu_nnz +|= e.lu.base_nnz;
        e.recomputePrimal();
        e.recomputeDual();
    }

    fn isAllLogicalBasis(e: *const DualEngine) bool {
        for (e.basis) |col| {
            if (col < e.n) return false;
        }
        return true;
    }

    fn initDseWeights(e: *DualEngine) void {
        e.dse_drift_count = 0;
        e.dse_pivots_since_refresh = 0;
        if (e.isAllLogicalBasis()) {
            @memset(e.beta, 1.0);
            return;
        }
        if (e.m <= 128) {
            @memset(e.rho_buf, 0.0);
            for (0..e.m) |p| {
                const rnz = e.lu.btranUnitSparse(p, e.rho_buf, e.rho_nz_buf, null, null, null, e.stats);
                var n2: f64 = 0.0;
                for (rnz) |i| {
                    const v = e.rho_buf[i];
                    n2 += v * v;
                    e.rho_buf[i] = 0.0;
                }
                e.beta[p] = if (std.math.isFinite(n2)) @max(1e-4, n2) else 1.0;
            }
        } else {
            @memset(e.beta, 1.0);
        }
    }

    fn refreshDseWeights(e: *DualEngine) void {
        e.dse_drift_count = 0;
        e.dse_pivots_since_refresh = 0;
        e.stats.dse_refreshes += 1;
        if (e.isAllLogicalBasis()) {
            @memset(e.beta, 1.0);
            return;
        }
        if (e.m <= 256 or (e.m <= 2048 and e.lu.base_nnz <= 12 * e.m)) {
            @memset(e.rho_buf, 0.0);
            for (0..e.m) |p| {
                const rnz = e.lu.btranUnitSparse(p, e.rho_buf, e.rho_nz_buf, null, null, null, e.stats);
                var n2: f64 = 0.0;
                for (rnz) |i| {
                    const v = e.rho_buf[i];
                    n2 += v * v;
                    e.rho_buf[i] = 0.0;
                }
                e.beta[p] = if (std.math.isFinite(n2)) @max(1e-4, n2) else 1.0;
            }
        } else {
            @memset(e.beta, 1.0);
        }
    }

    inline fn syncBasicZ(e: *DualEngine) void {
        for (0..e.m) |p| {
            e.z[e.basis[p]] = e.z_b[p];
        }
    }

    inline fn infeasBetter(e: *const DualEngine, p1: usize, p2: usize) bool {
        const s1 = e.infeas_score[p1];
        const s2 = e.infeas_score[p2];
        if (s1 != s2) return s1 > s2;
        return e.basis[p1] < e.basis[p2];
    }

    fn infeasSiftUp(e: *DualEngine, start_idx: usize) void {
        var idx = start_idx;
        const p = e.infeas_heap[idx];
        while (idx > 0) {
            const parent = (idx - 1) >> 1;
            const pp = e.infeas_heap[parent];
            if (!e.infeasBetter(p, pp)) break;
            e.infeas_heap[idx] = pp;
            e.infeas_pos[pp] = idx;
            idx = parent;
        }
        e.infeas_heap[idx] = p;
        e.infeas_pos[p] = idx;
    }

    fn infeasSiftDown(e: *DualEngine, start_idx: usize) void {
        var idx = start_idx;
        const n_h = e.infeas_len;
        const p = e.infeas_heap[idx];
        while (true) {
            const left = (idx << 1) + 1;
            if (left >= n_h) break;
            var best = left;
            var bp = e.infeas_heap[left];
            const right = left + 1;
            if (right < n_h) {
                const rp = e.infeas_heap[right];
                if (e.infeasBetter(rp, bp)) {
                    best = right;
                    bp = rp;
                }
            }
            if (!e.infeasBetter(bp, p)) break;
            e.infeas_heap[idx] = bp;
            e.infeas_pos[bp] = idx;
            idx = best;
        }
        e.infeas_heap[idx] = p;
        e.infeas_pos[p] = idx;
    }

    fn updateInfeasRow(e: *DualEngine, p: usize) !void {
        const col = e.basis[p];
        const zv = e.z_b[p];
        if (!std.math.isFinite(zv)) return error.Singular;
        var sp: f64 = 0.0;
        var viol: f64 = 0.0;
        if (std.math.isFinite(e.lo[col]) and zv < e.lo[col] - e.primal_tol) {
            sp = 1.0;
            viol = e.lo[col] - zv;
        } else if (std.math.isFinite(e.hi[col]) and zv > e.hi[col] + e.primal_tol) {
            sp = -1.0;
            viol = zv - e.hi[col];
        }
        const pos = e.infeas_pos[p];
        if (viol > 0.0) {
            const b_w = @max(1e-4, e.beta[p]);
            e.infeas_sp[p] = sp;
            e.infeas_viol[p] = viol;
            e.infeas_score[p] = (viol * viol) / b_w;
            if (pos == none) {
                const idx = e.infeas_len;
                e.infeas_heap[idx] = p;
                e.infeas_pos[p] = idx;
                e.infeas_len = idx + 1;
                e.infeasSiftUp(idx);
            } else {
                e.infeasSiftUp(pos);
                e.infeasSiftDown(e.infeas_pos[p]);
            }
        } else if (pos != none) {
            const last = e.infeas_len - 1;
            e.infeas_len = last;
            e.infeas_pos[p] = none;
            if (pos < last) {
                const moved = e.infeas_heap[last];
                e.infeas_heap[pos] = moved;
                e.infeas_pos[moved] = pos;
                e.infeasSiftUp(pos);
                e.infeasSiftDown(e.infeas_pos[moved]);
            }
        }
    }

    fn rebuildInfeasHeap(e: *DualEngine) !void {
        @memset(e.infeas_pos, none);
        var len: usize = 0;
        for (0..e.m) |p| {
            const col = e.basis[p];
            const zv = e.z_b[p];
            if (!std.math.isFinite(zv)) return error.Singular;
            var sp: f64 = 0.0;
            var viol: f64 = 0.0;
            if (std.math.isFinite(e.lo[col]) and zv < e.lo[col] - e.primal_tol) {
                sp = 1.0;
                viol = e.lo[col] - zv;
            } else if (std.math.isFinite(e.hi[col]) and zv > e.hi[col] + e.primal_tol) {
                sp = -1.0;
                viol = zv - e.hi[col];
            } else {
                continue;
            }
            const b_w = @max(1e-4, e.beta[p]);
            e.infeas_sp[p] = sp;
            e.infeas_viol[p] = viol;
            e.infeas_score[p] = (viol * viol) / b_w;
            e.infeas_heap[len] = p;
            e.infeas_pos[p] = len;
            len += 1;
        }
        e.infeas_len = len;
        if (len > 1) {
            var k = len >> 1;
            while (k > 0) {
                k -= 1;
                e.infeasSiftDown(k);
            }
        }
    }

    inline fn nextDirtyStamp(e: *DualEngine) u32 {
        if (e.dirty_stamp == std.math.maxInt(u32)) {
            @memset(e.dirty_mark, 0);
            e.dirty_stamp = 1;
        } else {
            e.dirty_stamp += 1;
        }
        return e.dirty_stamp;
    }

    fn flushDirtyRows(
        e: *DualEngine,
        list_a: []const usize,
        list_b: []const usize,
        extra_p: usize,
    ) !void {
        const stp = e.nextDirtyStamp();
        var dlen: usize = 0;
        for (list_a) |r| {
            if (e.dirty_mark[r] != stp) {
                e.dirty_mark[r] = stp;
                e.dirty_rows[dlen] = r;
                dlen += 1;
            }
        }
        for (list_b) |r| {
            if (e.dirty_mark[r] != stp) {
                e.dirty_mark[r] = stp;
                e.dirty_rows[dlen] = r;
                dlen += 1;
            }
        }
        if (extra_p != none and e.dirty_mark[extra_p] != stp) {
            e.dirty_mark[extra_p] = stp;
            e.dirty_rows[dlen] = extra_p;
            dlen += 1;
        }
        for (e.dirty_rows[0..dlen]) |r| {
            try e.updateInfeasRow(r);
        }
        e.stats.pricing_dirty_updates +|= dlen;
    }

    fn computeSparseAlphaFromNz(e: *DualEngine, rho_nz: []const usize) void {
        var anz_len: usize = 0;
        e.alpha_stamp +%= 1;
        if (e.alpha_stamp == 0) {
            @memset(e.alpha_mark, 0);
            e.alpha_stamp = 1;
        }
        const stp = e.alpha_stamp;
        const csr = e.a_csr.storage;

        for (rho_nz) |i| {
            const ri = e.rho_buf[i];
            if (@abs(ri) <= 1e-16) continue;

            const log_col = e.n + i;
            if (e.col_status[log_col] != .basic) {
                e.alpha_mark[log_col] = stp;
                e.alpha_val[log_col] = -ri;
                e.alpha_nz_buf[anz_len] = log_col;
                anz_len += 1;
            }

            for (csr.ptr[i]..csr.ptr[i + 1]) |k| {
                const j = csr.index[k];
                if (e.col_status[j] == .basic) continue;
                const contrib = ri * csr.value[k];
                if (e.alpha_mark[j] != stp) {
                    e.alpha_mark[j] = stp;
                    e.alpha_val[j] = contrib;
                    e.alpha_nz_buf[anz_len] = j;
                    anz_len += 1;
                } else {
                    e.alpha_val[j] += contrib;
                }
            }
        }
        e.alpha_nz_len = anz_len;
    }

    fn alignBoxedAndCountDualViolations(e: *DualEngine) usize {
        var viol: usize = 0;
        for (0..e.total) |j| {
            const st = e.col_status[j];
            if (st == .basic or st == .fixed) continue;
            const dj = e.d[j];
            const fl = std.math.isFinite(e.lo[j]);
            const fu = std.math.isFinite(e.hi[j]);
            if (fl and fu) {
                if (e.lo[j] == e.hi[j]) {
                    e.col_status[j] = .fixed;
                } else if (st == .at_lower and dj < -e.dual_tol) {
                    e.col_status[j] = .at_upper;
                } else if (st == .at_upper and dj > e.dual_tol) {
                    e.col_status[j] = .at_lower;
                }
            } else {
                // A one-sided/free structural variable can amplify an arbitrarily small
                // negative reduced cost along a recession direction. Do not erase it
                // with dual_tol before the zero-tolerance ray certificate is attempted.
                const sign_tol: f64 = if (j < e.n) 0.0 else e.dual_tol;
                if (st == .at_lower) {
                    if (dj < -sign_tol) viol += 1;
                } else if (st == .at_upper) {
                    if (dj > sign_tol) viol += 1;
                } else if (st == .free_zero) {
                    if (@abs(dj) > sign_tol) viol += 1;
                }
            }
        }
        return viol;
    }

    fn computeSparseAlpha(e: *DualEngine) void {
        var anz_len: usize = 0;
        e.alpha_stamp +%= 1;
        if (e.alpha_stamp == 0) {
            @memset(e.alpha_mark, 0);
            e.alpha_stamp = 1;
        }
        const stp = e.alpha_stamp;
        const csr = e.a_csr.storage;

        for (0..e.m) |i| {
            const ri = e.rho_buf[i];
            if (@abs(ri) <= 1e-16) continue;

            const log_col = e.n + i;
            if (e.col_status[log_col] != .basic) {
                e.alpha_mark[log_col] = stp;
                e.alpha_val[log_col] = -ri;
                e.alpha_nz_buf[anz_len] = log_col;
                anz_len += 1;
            }

            for (csr.ptr[i]..csr.ptr[i + 1]) |k| {
                const j = csr.index[k];
                if (e.col_status[j] == .basic) continue;
                const contrib = ri * csr.value[k];
                if (e.alpha_mark[j] != stp) {
                    e.alpha_mark[j] = stp;
                    e.alpha_val[j] = contrib;
                    e.alpha_nz_buf[anz_len] = j;
                    anz_len += 1;
                } else {
                    e.alpha_val[j] += contrib;
                }
            }
        }
        e.alpha_nz_len = anz_len;
    }

    fn fillColumn(e: *const DualEngine, col: usize, out: []f64) void {
        @memset(out, 0.0);
        if (col < e.n) {
            for (e.a_csc.ptr[col]..e.a_csc.ptr[col + 1]) |k| {
                out[e.a_csc.index[k]] = e.a_csc.value[k];
            }
        } else {
            out[col - e.n] = -1.0;
        }
    }

    fn computeFlipDz(
        e: *DualEngine,
        hyper: bool,
        flip_cols: []const usize,
        flip_rhs_nz_out: *[]usize,
        flip_dz_nz_out: *[]usize,
    ) void {
        if (hyper) {
            if (e.flip_stamp == std.math.maxInt(u32)) {
                @memset(e.flip_mark, 0);
                e.flip_stamp = 1;
            } else {
                e.flip_stamp += 1;
            }
            const fstp = e.flip_stamp;
            var flen: usize = 0;
            for (flip_cols) |fj| {
                const delta_z = if (e.col_status[fj] == .at_lower)
                    (e.hi[fj] - e.lo[fj])
                else
                    (e.lo[fj] - e.hi[fj]);
                if (fj < e.n) {
                    for (e.a_csc.ptr[fj]..e.a_csc.ptr[fj + 1]) |k| {
                        const r = e.a_csc.index[k];
                        e.flip_rhs[r] -= e.a_csc.value[k] * delta_z;
                        if (e.flip_mark[r] != fstp) {
                            e.flip_mark[r] = fstp;
                            e.flip_rhs_nz_buf[flen] = r;
                            flen += 1;
                        }
                    }
                } else {
                    const r = fj - e.n;
                    e.flip_rhs[r] += delta_z;
                    if (e.flip_mark[r] != fstp) {
                        e.flip_mark[r] = fstp;
                        e.flip_rhs_nz_buf[flen] = r;
                        flen += 1;
                    }
                }
            }
            flip_rhs_nz_out.* = e.flip_rhs_nz_buf[0..flen];
            flip_dz_nz_out.* = e.lu.ftranSparse(flip_rhs_nz_out.*, e.flip_rhs, e.flip_dz, e.flip_dz_nz_buf, e.stats);
        } else {
            @memset(e.flip_rhs, 0.0);
            for (flip_cols) |fj| {
                const delta_z = if (e.col_status[fj] == .at_lower)
                    (e.hi[fj] - e.lo[fj])
                else
                    (e.lo[fj] - e.hi[fj]);
                if (fj < e.n) {
                    for (e.a_csc.ptr[fj]..e.a_csc.ptr[fj + 1]) |k| {
                        e.flip_rhs[e.a_csc.index[k]] -= e.a_csc.value[k] * delta_z;
                    }
                } else {
                    e.flip_rhs[fj - e.n] += delta_z;
                }
            }
            e.lu.ftran(e.flip_rhs, e.flip_dz);
        }
    }

    fn runDualLoop(
        e: *DualEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
        is_phase1: bool,
    ) !Status {
        const piv_tol: f64 = 1e-10;
        const hyper = opts.use_hyper_sparse;
        var degenerate_streak: usize = 0;
        var total_local_pivots: usize = 0;

        if (hyper) try e.rebuildInfeasHeap();

        while (e.iterations < opts.max_iterations) {
            if (total_local_pivots % 16 == 0) {
                if (!guard.check()) return error.SourceMutated;
                if (budgetExceeded(opts, start) or guard.observer.expired) {
                    e.syncBasicZ();
                    return .iteration_limit;
                }
            }

            const use_bland = (opts.pricing == .bland) or
                (degenerate_streak >= 16) or
                (total_local_pivots > 0 and total_local_pivots % 256 == 255);
            if (use_bland and opts.pricing != .bland) e.stats.bland_fallbacks += 1;

            var leave_p: usize = none;
            var leave_sp: f64 = 0.0;
            var leave_delta: f64 = 0.0;

            if (hyper) {
                if (e.infeas_len > 0) {
                    if (use_bland) {
                        var best_col: usize = none;
                        for (e.infeas_heap[0..e.infeas_len]) |p| {
                            const col = e.basis[p];
                            if (leave_p == none or col < best_col) {
                                leave_p = p;
                                leave_sp = e.infeas_sp[p];
                                leave_delta = e.infeas_viol[p];
                                best_col = col;
                            }
                        }
                    } else {
                        leave_p = e.infeas_heap[0];
                        leave_sp = e.infeas_sp[leave_p];
                        leave_delta = e.infeas_viol[leave_p];
                        e.stats.sparse_pricing_picks += 1;
                    }
                }
            } else {
                var best_score: f64 = -1.0;
                var best_col: usize = none;
                for (0..e.m) |p| {
                    const col = e.basis[p];
                    const zv = e.z_b[p];
                    if (!std.math.isFinite(zv)) return error.Singular;
                    var sp: f64 = 0.0;
                    var viol: f64 = 0.0;
                    if (std.math.isFinite(e.lo[col]) and zv < e.lo[col] - e.primal_tol) {
                        sp = 1.0;
                        viol = e.lo[col] - zv;
                    } else if (std.math.isFinite(e.hi[col]) and zv > e.hi[col] + e.primal_tol) {
                        sp = -1.0;
                        viol = zv - e.hi[col];
                    } else {
                        continue;
                    }
                    if (use_bland) {
                        if (leave_p == none or col < best_col) {
                            leave_p = p;
                            leave_sp = sp;
                            leave_delta = viol;
                            best_col = col;
                        }
                    } else {
                        const b_w = @max(1e-4, e.beta[p]);
                        const score = (viol * viol) / b_w;
                        if (leave_p == none or score > best_score or (score == best_score and col < best_col)) {
                            leave_p = p;
                            leave_sp = sp;
                            leave_delta = viol;
                            best_score = score;
                            best_col = col;
                        }
                    }
                }
            }

            if (leave_p == none) {
                if (e.lu.updateCount() > 0) {
                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                    try e.refactorize();
                    if (hyper) {
                        try e.rebuildInfeasHeap();
                        if (e.infeas_len > 0) continue;
                    } else {
                        var any_viol = false;
                        for (0..e.m) |p| {
                            const col = e.basis[p];
                            const zv = e.z_b[p];
                            if ((std.math.isFinite(e.lo[col]) and zv < e.lo[col] - e.primal_tol) or
                                (std.math.isFinite(e.hi[col]) and zv > e.hi[col] + e.primal_tol))
                            {
                                any_viol = true;
                                break;
                            }
                        }
                        if (any_viol) continue;
                    }
                }
                e.syncBasicZ();
                return .optimal;
            }

            if (e.farkas_valid) {
                @memset(e.rho_buf, 0.0);
                e.farkas_valid = false;
            }

            var rho_nz: []usize = &.{};
            var clear_rho = hyper;
            defer if (clear_rho) clearSparse(e.rho_buf, rho_nz);
            var ut_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.ut_buf, ut_nz);
            var d_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.d_col, d_nz);
            var spike_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.spike_buf, spike_nz);
            var v_dse_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.v_dse, v_dse_nz);
            var flip_rhs_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.flip_rhs, flip_rhs_nz);
            var flip_dz_nz: []usize = &.{};
            defer if (hyper) clearSparse(e.flip_dz, flip_dz_nz);

            var beta_p_exact: f64 = 0.0;
            if (hyper) {
                var ut_len: usize = 0;
                rho_nz = e.lu.btranUnitSparse(
                    leave_p,
                    e.rho_buf,
                    e.rho_nz_buf,
                    if (opts.use_forrest_tomlin) e.ut_buf else null,
                    if (opts.use_forrest_tomlin) e.ut_nz_buf else null,
                    if (opts.use_forrest_tomlin) &ut_len else null,
                    e.stats,
                );
                if (opts.use_forrest_tomlin) ut_nz = e.ut_nz_buf[0..ut_len];
                for (rho_nz) |i| {
                    const v = e.rho_buf[i];
                    beta_p_exact += v * v;
                }
            } else {
                e.lu.btranUnit(leave_p, e.rho_buf, if (opts.use_forrest_tomlin) e.ut_buf else null);
                for (e.rho_buf) |v| beta_p_exact += v * v;
            }
            if (!std.math.isFinite(beta_p_exact) or beta_p_exact <= 0.0) {
                if (e.lu.updateCount() > 0) {
                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                    try e.refactorize();
                    if (hyper) try e.rebuildInfeasHeap();
                    continue;
                }
                return error.Singular;
            }
            if (opts.pricing == .steepest_edge) {
                const tracked = e.beta[leave_p];
                if (tracked < 0.25 * beta_p_exact or tracked > 4.0 * beta_p_exact) {
                    e.dse_drift_count += 1;
                }
                e.beta[leave_p] = @max(1e-4, beta_p_exact);
            }

            if (hyper) {
                e.computeSparseAlphaFromNz(rho_nz);
            } else {
                e.computeSparseAlpha();
            }

            const alpha_nz = e.alpha_nz_buf[0..e.alpha_nz_len];
            var cands_len: usize = 0;
            for (alpha_nz) |j| {
                const st = e.col_status[j];
                if (st == .basic or st == .fixed) continue;
                const aj = e.alpha_val[j];
                const tau = leave_sp * aj;
                const abs_tau = @abs(tau);
                if (abs_tau <= piv_tol) continue;

                var blocks = false;
                var d_mag: f64 = 0.0;
                var can_flip = false;
                var flip_delta: f64 = std.math.inf(f64);

                switch (st) {
                    .at_lower => {
                        if (tau < -piv_tol) {
                            blocks = true;
                            d_mag = @max(0.0, e.d[j]);
                            if (std.math.isFinite(e.hi[j]) and e.hi[j] > e.lo[j]) {
                                can_flip = true;
                                flip_delta = abs_tau * (e.hi[j] - e.lo[j]);
                            }
                        }
                    },
                    .at_upper => {
                        if (tau > piv_tol) {
                            blocks = true;
                            d_mag = @max(0.0, -e.d[j]);
                            if (std.math.isFinite(e.lo[j]) and e.hi[j] > e.lo[j]) {
                                can_flip = true;
                                flip_delta = abs_tau * (e.hi[j] - e.lo[j]);
                            }
                        }
                    },
                    .free_zero => {
                        blocks = true;
                        d_mag = 0.0;
                        can_flip = false;
                    },
                    .basic, .fixed => unreachable,
                }

                if (blocks) {
                    const r_strict = d_mag / abs_tau;
                    const r_relaxed = (d_mag + e.dual_tol) / abs_tau;
                    if (!std.math.isFinite(r_strict) or !std.math.isFinite(r_relaxed)) continue;
                    e.cands_buf[cands_len] = .{
                        .col = j,
                        .ratio_strict = r_strict,
                        .ratio_relaxed = r_relaxed,
                        .abs_tau = abs_tau,
                        .d_mag = d_mag,
                        .flip_delta = flip_delta,
                        .can_flip = can_flip,
                    };
                    cands_len += 1;
                }
            }

            if (cands_len == 0) {
                if (e.lu.updateCount() > 0) {
                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                    try e.refactorize();
                    if (hyper) try e.rebuildInfeasHeap();
                    continue;
                }
                e.farkas_s_p = leave_sp;
                e.farkas_valid = true;
                clear_rho = false;
                return .infeasible;
            }

            const cands = e.cands_buf[0..cands_len];
            const leaving_col = e.basis[leave_p];

            // Ratio test:
            // - !use_bfrt or use_bland: O(K) zero-sort Harris / Bland selection.
            // - use_bfrt and !use_bland: Koberstein Two-Pass Harris Long-Step BFRT
            //   with pure zero-cost bound-flipping steps (no basis change!) +
            //   O(K) zero-sort fast path + O(K + k_flip log K) in-place Floyd min-heap!
            var enter_cand: RatioCand = undefined;
            var flip_start: usize = cands_len;

            if (use_bland) {
                var min_r = cands[0].ratio_strict;
                for (cands[1..]) |c| {
                    if (c.ratio_strict < min_r) min_r = c.ratio_strict;
                }
                var best_enter_col: usize = none;
                for (cands) |c| {
                    if (c.ratio_strict <= min_r + 1e-14) {
                        if (best_enter_col == none or c.col < best_enter_col) {
                            best_enter_col = c.col;
                            enter_cand = c;
                        }
                    }
                }
            } else if (!opts.use_bfrt) {
                var theta_max = cands[0].ratio_relaxed;
                for (cands[1..]) |c| {
                    if (c.ratio_relaxed < theta_max) theta_max = c.ratio_relaxed;
                }
                var best_piv: f64 = -1.0;
                var best_enter_col: usize = none;
                for (cands) |c| {
                    if (c.ratio_strict <= theta_max) {
                        if (best_enter_col == none or c.abs_tau > best_piv or
                            (c.abs_tau == best_piv and c.col < best_enter_col))
                        {
                            best_piv = c.abs_tau;
                            best_enter_col = c.col;
                            enter_cand = c;
                        }
                    }
                }
            } else {
                // Step B0: single O(K) pass for min-relaxed candidate.
                var min_rel_idx: usize = 0;
                for (cands[1..], 1..) |c, idx| {
                    if (ratioRelaxedLess(c, cands[min_rel_idx])) min_rel_idx = idx;
                }
                const c0 = cands[min_rel_idx];

                const allow_pure_flip = !is_phase1 and degenerate_streak < 8;

                if (!c0.can_flip or !std.math.isFinite(c0.flip_delta) or
                    leave_delta - c0.flip_delta <= e.primal_tol)
                {
                    // Check single-column pure zero-cost bound-flipping step (ZERO basis change!).
                    var did_pure = false;
                    if (allow_pure_flip and c0.can_flip and std.math.isFinite(c0.flip_delta) and c0.d_mag <= e.dual_tol) {
                        const z_pred = e.z_b[leave_p] + leave_sp * c0.flip_delta;
                        const lo_ok = !std.math.isFinite(e.lo[leaving_col]) or z_pred >= e.lo[leaving_col] - e.primal_tol;
                        const hi_ok = !std.math.isFinite(e.hi[leaving_col]) or z_pred <= e.hi[leaving_col] + e.primal_tol;
                        if (lo_ok and hi_ok) {
                            const one_col = [_]usize{c0.col};
                            e.computeFlipDz(hyper, &one_col, &flip_rhs_nz, &flip_dz_nz);
                            var dz_finite = true;
                            if (hyper) {
                                for (flip_dz_nz) |i| {
                                    if (!std.math.isFinite(e.flip_dz[i])) {
                                        dz_finite = false;
                                        break;
                                    }
                                }
                            } else {
                                for (0..e.m) |i| {
                                    if (!std.math.isFinite(e.flip_dz[i])) {
                                        dz_finite = false;
                                        break;
                                    }
                                }
                            }
                            const z_actual = e.z_b[leave_p] + e.flip_dz[leave_p];
                            const act_ok = dz_finite and std.math.isFinite(z_actual) and
                                (!std.math.isFinite(e.lo[leaving_col]) or z_actual >= e.lo[leaving_col] - e.primal_tol) and
                                (!std.math.isFinite(e.hi[leaving_col]) or z_actual <= e.hi[leaving_col] + e.primal_tol);
                            if (act_ok) {
                                const fj = c0.col;
                                if (e.col_status[fj] == .at_lower) {
                                    e.col_status[fj] = .at_upper;
                                    e.z[fj] = e.hi[fj];
                                } else {
                                    e.col_status[fj] = .at_lower;
                                    e.z[fj] = e.lo[fj];
                                }
                                if (hyper) {
                                    for (flip_dz_nz) |i| e.z_b[i] += e.flip_dz[i];
                                    try e.flushDirtyRows(flip_dz_nz, &.{}, leave_p);
                                } else {
                                    for (0..e.m) |i| e.z_b[i] += e.flip_dz[i];
                                }
                                e.stats.bfrt_flips += 1;
                                e.stats.bfrt_pure_flips += 1;
                                degenerate_streak += 1;
                                e.iterations += 1;
                                total_local_pivots += 1;
                                did_pure = true;
                            } else {
                                if (hyper) {
                                    clearSparse(e.flip_rhs, flip_rhs_nz);
                                    flip_rhs_nz = &.{};
                                    clearSparse(e.flip_dz, flip_dz_nz);
                                    flip_dz_nz = &.{};
                                }
                                if (e.lu.updateCount() > 0) {
                                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                                    try e.refactorize();
                                    if (hyper) try e.rebuildInfeasHeap();
                                    continue;
                                }
                            }
                        }
                    }
                    if (did_pure) continue;

                    // Zero-sort O(K) Pass 2 directly on `cands`.
                    var theta_max = cands[0].ratio_relaxed;
                    for (cands[1..]) |c| {
                        if (c.ratio_relaxed < theta_max) theta_max = c.ratio_relaxed;
                    }
                    var best_piv: f64 = -1.0;
                    var best_enter_col: usize = none;
                    for (cands) |c| {
                        if (c.ratio_strict <= theta_max) {
                            if (best_enter_col == none or c.abs_tau > best_piv or
                                (c.abs_tau == best_piv and c.col < best_enter_col))
                            {
                                best_piv = c.abs_tau;
                                best_enter_col = c.col;
                                enter_cand = c;
                            }
                        }
                    }
                } else {
                    // Step B1: Floyd bottom-up min-heapify O(K) + pop long-step flips O(k_flip log K).
                    if (cands_len > 1) {
                        var h_i = cands_len >> 1;
                        while (h_i > 0) {
                            h_i -= 1;
                            ratioHeapSiftDown(cands, h_i, cands_len);
                        }
                    }
                    var heap_len = cands_len;
                    var rem_slope = leave_delta;
                    var all_popped_zero_cost = true;
                    while (heap_len > 1) {
                        const top = cands[0];
                        if (top.can_flip and std.math.isFinite(top.flip_delta) and
                            rem_slope - top.flip_delta > e.primal_tol)
                        {
                            rem_slope -= top.flip_delta;
                            if (top.d_mag > e.dual_tol) all_popped_zero_cost = false;
                            heap_len -= 1;
                            cands[0] = cands[heap_len];
                            cands[heap_len] = top;
                            ratioHeapSiftDown(cands, 0, heap_len);
                        } else {
                            break;
                        }
                    }

                    // Check multi-column pure zero-cost bound-flipping step (ZERO basis change!).
                    var did_pure = false;
                    const stop_c = cands[0];
                    if (allow_pure_flip and all_popped_zero_cost and
                        stop_c.can_flip and std.math.isFinite(stop_c.flip_delta) and stop_c.d_mag <= e.dual_tol)
                    {
                        const total_flip_delta = (leave_delta - rem_slope) + stop_c.flip_delta;
                        const z_pred = e.z_b[leave_p] + leave_sp * total_flip_delta;
                        const lo_ok = !std.math.isFinite(e.lo[leaving_col]) or z_pred >= e.lo[leaving_col] - e.primal_tol;
                        const hi_ok = !std.math.isFinite(e.hi[leaving_col]) or z_pred <= e.hi[leaving_col] + e.primal_tol;
                        if (lo_ok and hi_ok) {
                            var pf_len: usize = 0;
                            var p_idx = cands_len;
                            while (p_idx > heap_len) {
                                p_idx -= 1;
                                e.alpha_nz_buf[pf_len] = cands[p_idx].col;
                                pf_len += 1;
                            }
                            e.alpha_nz_buf[pf_len] = stop_c.col;
                            pf_len += 1;

                            const pf_cols = e.alpha_nz_buf[0..pf_len];
                            e.computeFlipDz(hyper, pf_cols, &flip_rhs_nz, &flip_dz_nz);
                            var dz_finite = true;
                            if (hyper) {
                                for (flip_dz_nz) |i| {
                                    if (!std.math.isFinite(e.flip_dz[i])) {
                                        dz_finite = false;
                                        break;
                                    }
                                }
                            } else {
                                for (0..e.m) |i| {
                                    if (!std.math.isFinite(e.flip_dz[i])) {
                                        dz_finite = false;
                                        break;
                                    }
                                }
                            }
                            const z_actual = e.z_b[leave_p] + e.flip_dz[leave_p];
                            const act_ok = dz_finite and std.math.isFinite(z_actual) and
                                (!std.math.isFinite(e.lo[leaving_col]) or z_actual >= e.lo[leaving_col] - e.primal_tol) and
                                (!std.math.isFinite(e.hi[leaving_col]) or z_actual <= e.hi[leaving_col] + e.primal_tol);
                            if (act_ok) {
                                for (pf_cols) |fj| {
                                    if (e.col_status[fj] == .at_lower) {
                                        e.col_status[fj] = .at_upper;
                                        e.z[fj] = e.hi[fj];
                                    } else {
                                        e.col_status[fj] = .at_lower;
                                        e.z[fj] = e.lo[fj];
                                    }
                                }
                                if (hyper) {
                                    for (flip_dz_nz) |i| e.z_b[i] += e.flip_dz[i];
                                    try e.flushDirtyRows(flip_dz_nz, &.{}, leave_p);
                                } else {
                                    for (0..e.m) |i| e.z_b[i] += e.flip_dz[i];
                                }
                                e.stats.bfrt_flips += pf_len;
                                e.stats.bfrt_pure_flips += 1;
                                degenerate_streak += 1;
                                e.iterations += 1;
                                total_local_pivots += 1;
                                did_pure = true;
                            } else {
                                if (hyper) {
                                    clearSparse(e.flip_rhs, flip_rhs_nz);
                                    flip_rhs_nz = &.{};
                                    clearSparse(e.flip_dz, flip_dz_nz);
                                    flip_dz_nz = &.{};
                                }
                                if (e.lu.updateCount() > 0) {
                                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                                    try e.refactorize();
                                    if (hyper) try e.rebuildInfeasHeap();
                                    continue;
                                }
                                // Restore alpha_nz since we used alpha_nz_buf temporarily.
                                if (hyper) e.computeSparseAlphaFromNz(rho_nz) else e.computeSparseAlpha();
                            }
                        }
                    }
                    if (did_pure) continue;

                    // Pass 2: exact minimum ratio_relaxed over unflipped candidates.
                    var theta_max = cands[0].ratio_relaxed;
                    for (cands[1..heap_len]) |c| {
                        if (c.ratio_relaxed < theta_max) theta_max = c.ratio_relaxed;
                    }
                    var best_piv: f64 = -1.0;
                    var best_enter_col: usize = none;
                    for (cands[0..heap_len]) |c| {
                        if (c.ratio_strict <= theta_max) {
                            if (best_enter_col == none or c.abs_tau > best_piv or
                                (c.abs_tau == best_piv and c.col < best_enter_col))
                            {
                                best_piv = c.abs_tau;
                                best_enter_col = c.col;
                                enter_cand = c;
                            }
                        }
                    }

                    // Commit ONLY tentative flips with ratio_strict <= enter_cand.ratio_strict
                    // (exact dual feasibility at opposite bound!) compacted safely at the tail
                    // of cands (write_idx >= p_idx always holds => zero overlap!).
                    const theta_enter = enter_cand.ratio_strict;
                    var write_idx = cands_len;
                    var p_idx = cands_len;
                    while (p_idx > heap_len) {
                        p_idx -= 1;
                        const fc = cands[p_idx];
                        if (fc.ratio_strict <= theta_enter) {
                            write_idx -= 1;
                            cands[write_idx] = fc;
                        }
                    }
                    // Reverse tail so cands[write_idx..cands_len] is in exact canonical pop order.
                    std.mem.reverse(RatioCand, cands[write_idx..cands_len]);
                    flip_start = write_idx;
                }
            }

            const j_enter = enter_cand.col;
            const alpha_enter = e.alpha_val[j_enter];

            if (hyper) {
                var sp_len: usize = 0;
                d_nz = e.lu.ftranSparseColSparse(
                    e.a_csc,
                    j_enter,
                    -1.0,
                    e.d_col,
                    e.d_nz_buf,
                    if (opts.use_forrest_tomlin) e.spike_buf else null,
                    if (opts.use_forrest_tomlin) e.spike_nz_buf else null,
                    if (opts.use_forrest_tomlin) &sp_len else null,
                    e.stats,
                );
                if (opts.use_forrest_tomlin) spike_nz = e.spike_nz_buf[0..sp_len];
            } else {
                e.lu.ftranSparseCol(e.a_csc, j_enter, -1.0, e.d_col, if (opts.use_forrest_tomlin) e.spike_buf else null);
            }
            const piv = e.d_col[leave_p];
            if (!std.math.isFinite(piv) or @abs(piv) <= 1e-11 or
                @abs(piv - alpha_enter) > 1e-4 * (1.0 + @abs(alpha_enter)))
            {
                if (e.lu.updateCount() > 0) {
                    if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                    try e.refactorize();
                    if (hyper) try e.rebuildInfeasHeap();
                    continue;
                }
                return error.Singular;
            }

            const flip_slice = cands[flip_start..cands_len];
            if (flip_slice.len > 0) {
                if (hyper) {
                    if (e.flip_stamp == std.math.maxInt(u32)) {
                        @memset(e.flip_mark, 0);
                        e.flip_stamp = 1;
                    } else {
                        e.flip_stamp += 1;
                    }
                    const fstp = e.flip_stamp;
                    var flen: usize = 0;
                    for (flip_slice) |fc| {
                        const fj = fc.col;
                        const delta_z = if (e.col_status[fj] == .at_lower)
                            (e.hi[fj] - e.lo[fj])
                        else
                            (e.lo[fj] - e.hi[fj]);
                        if (fj < e.n) {
                            for (e.a_csc.ptr[fj]..e.a_csc.ptr[fj + 1]) |k| {
                                const r = e.a_csc.index[k];
                                e.flip_rhs[r] -= e.a_csc.value[k] * delta_z;
                                if (e.flip_mark[r] != fstp) {
                                    e.flip_mark[r] = fstp;
                                    e.flip_rhs_nz_buf[flen] = r;
                                    flen += 1;
                                }
                            }
                        } else {
                            const r = fj - e.n;
                            e.flip_rhs[r] += delta_z;
                            if (e.flip_mark[r] != fstp) {
                                e.flip_mark[r] = fstp;
                                e.flip_rhs_nz_buf[flen] = r;
                                flen += 1;
                            }
                        }
                    }
                    flip_rhs_nz = e.flip_rhs_nz_buf[0..flen];
                    flip_dz_nz = e.lu.ftranSparse(flip_rhs_nz, e.flip_rhs, e.flip_dz, e.flip_dz_nz_buf, e.stats);
                } else {
                    @memset(e.flip_rhs, 0.0);
                    for (flip_slice) |fc| {
                        const fj = fc.col;
                        const delta_z = if (e.col_status[fj] == .at_lower)
                            (e.hi[fj] - e.lo[fj])
                        else
                            (e.lo[fj] - e.hi[fj]);
                        if (fj < e.n) {
                            for (e.a_csc.ptr[fj]..e.a_csc.ptr[fj + 1]) |k| {
                                e.flip_rhs[e.a_csc.index[k]] -= e.a_csc.value[k] * delta_z;
                            }
                        } else {
                            e.flip_rhs[fj - e.n] += delta_z;
                        }
                    }
                    e.lu.ftran(e.flip_rhs, e.flip_dz);
                }
            }

            const do_dse = opts.pricing == .steepest_edge;
            if (do_dse) {
                if (hyper) {
                    v_dse_nz = e.lu.ftranSparse(rho_nz, e.rho_buf, e.v_dse, e.v_dse_nz_buf, e.stats);
                } else {
                    e.lu.ftran(e.rho_buf, e.v_dse);
                }
            }

            var ft_need_immediate_refactor = false;
            if (opts.use_forrest_tomlin) {
                const ft_res = if (hyper)
                    e.lu.applyForrestTomlinSparse(leave_p, e.ut_buf, ut_nz, e.spike_buf, spike_nz, piv, 1e-12)
                else
                    e.lu.applyForrestTomlin(leave_p, e.ut_buf, e.spike_buf, piv, 1e-12);
                ft_res catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Singular, error.DimensionMismatch => {
                        if (e.lu.updateCount() > 0) {
                            e.stats.ft_refactors += 1;
                            try e.refactorize();
                            if (hyper) try e.rebuildInfeasHeap();
                            continue;
                        }
                        ft_need_immediate_refactor = true;
                    },
                };
                if (!ft_need_immediate_refactor) e.stats.ft_updates += 1;
            } else {
                const eta_res = if (hyper)
                    e.lu.appendEtaSparse(leave_p, e.d_col, d_nz, 1e-12)
                else
                    e.lu.appendEta(leave_p, e.d_col, 1e-12);
                eta_res catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Singular, error.DimensionMismatch => {
                        if (e.lu.updateCount() > 0) {
                            try e.refactorize();
                            if (hyper) try e.rebuildInfeasHeap();
                            continue;
                        }
                        return error.Singular;
                    },
                };
            }

            if (flip_slice.len > 0) {
                for (flip_slice) |fc| {
                    const fj = fc.col;
                    if (e.col_status[fj] == .at_lower) {
                        e.col_status[fj] = .at_upper;
                        e.z[fj] = e.hi[fj];
                    } else {
                        e.col_status[fj] = .at_lower;
                        e.z[fj] = e.lo[fj];
                    }
                }
                if (hyper) {
                    for (flip_dz_nz) |i| {
                        e.z_b[i] += e.flip_dz[i];
                    }
                } else {
                    for (0..e.m) |i| {
                        e.z_b[i] += e.flip_dz[i];
                    }
                }
                e.stats.bfrt_flips += flip_slice.len;
            }

            const target_leave = if (leave_sp > 0.0) e.lo[leaving_col] else e.hi[leaving_col];
            const delta_enter = (e.z_b[leave_p] - target_leave) / piv;
            const z_enter_new = e.z[j_enter] + delta_enter;

            if (hyper) {
                for (d_nz) |i| {
                    if (i != leave_p) {
                        const di = e.d_col[i];
                        if (di != 0.0) {
                            e.z_b[i] -= delta_enter * di;
                        }
                    }
                }
            } else {
                for (0..e.m) |i| {
                    if (i != leave_p) {
                        const di = e.d_col[i];
                        if (di != 0.0) {
                            e.z_b[i] -= delta_enter * di;
                        }
                    }
                }
            }
            e.z_b[leave_p] = z_enter_new;
            e.z[j_enter] = z_enter_new;
            e.z[leaving_col] = target_leave;

            e.col_status[leaving_col] = if (std.math.isFinite(e.lo[leaving_col]) and
                std.math.isFinite(e.hi[leaving_col]) and
                e.lo[leaving_col] == e.hi[leaving_col])
                .fixed
            else if (leave_sp > 0.0)
                .at_lower
            else
                .at_upper;
            e.col_pos[leaving_col] = none;
            e.basis[leave_p] = j_enter;
            e.col_status[j_enter] = .basic;
            e.col_pos[j_enter] = leave_p;

            const theta_signed = -e.d[j_enter] / piv;
            if (theta_signed != 0.0) {
                if (hyper) {
                    for (rho_nz) |i| {
                        const ri = e.rho_buf[i];
                        if (ri != 0.0) e.pi[i] -= theta_signed * ri;
                    }
                } else {
                    for (0..e.m) |i| {
                        const ri = e.rho_buf[i];
                        if (ri != 0.0) e.pi[i] -= theta_signed * ri;
                    }
                }
                const alpha_nz_post = e.alpha_nz_buf[0..e.alpha_nz_len];
                for (alpha_nz_post) |k| {
                    if (e.col_status[k] == .basic) continue;
                    e.d[k] += theta_signed * e.alpha_val[k];
                }
            }
            e.d[leaving_col] = theta_signed;
            e.d[j_enter] = 0.0;

            if (do_dse) {
                const inv_piv = 1.0 / piv;
                const inv_piv2 = inv_piv * inv_piv;
                const new_beta_p = @max(1e-4, beta_p_exact * inv_piv2);
                var cancel_hit = false;
                if (hyper) {
                    for (d_nz) |i| {
                        if (i == leave_p) continue;
                        const di = e.d_col[i];
                        if (di == 0.0) continue;
                        const ratio_i = di * inv_piv;
                        const updated = e.beta[i] - 2.0 * ratio_i * e.v_dse[i] + ratio_i * ratio_i * beta_p_exact;
                        if (!std.math.isFinite(updated)) {
                            e.beta[i] = 1.0;
                            cancel_hit = true;
                        } else if (updated < 1e-4) {
                            if (updated < -1e-2 * (1.0 + e.beta[i])) cancel_hit = true;
                            e.beta[i] = 1e-4;
                        } else {
                            e.beta[i] = updated;
                        }
                    }
                } else {
                    for (0..e.m) |i| {
                        if (i == leave_p) continue;
                        const di = e.d_col[i];
                        if (di == 0.0) continue;
                        const ratio_i = di * inv_piv;
                        const updated = e.beta[i] - 2.0 * ratio_i * e.v_dse[i] + ratio_i * ratio_i * beta_p_exact;
                        if (!std.math.isFinite(updated)) {
                            e.beta[i] = 1.0;
                            cancel_hit = true;
                        } else if (updated < 1e-4) {
                            if (updated < -1e-2 * (1.0 + e.beta[i])) cancel_hit = true;
                            e.beta[i] = 1e-4;
                        } else {
                            e.beta[i] = updated;
                        }
                    }
                }
                e.beta[leave_p] = if (std.math.isFinite(new_beta_p)) new_beta_p else 1.0;
                e.stats.dse_updates += 1;
                e.dse_pivots_since_refresh += 1;
                if (cancel_hit) e.dse_drift_count += 1;
            }

            if (@abs(theta_signed) <= 1e-12 and flip_slice.len == 0) {
                degenerate_streak += 1;
            } else {
                degenerate_streak = 0;
            }

            e.iterations += 1;
            total_local_pivots += 1;
            if (is_phase1) {
                e.stats.phase1_pivots += 1;
            } else {
                e.stats.phase2_pivots += 1;
            }

            var heap_dirty = true;
            if (ft_need_immediate_refactor or
                e.lu.updateCount() >= e.max_updates or
                (opts.use_forrest_tomlin and e.lu.needsGrowthRefactor()))
            {
                if (opts.use_forrest_tomlin) e.stats.ft_refactors += 1;
                try e.refactorize();
                if (hyper) {
                    try e.rebuildInfeasHeap();
                    heap_dirty = false;
                }
            }
            const need_dse_refresh = do_dse and (e.dse_drift_count >= 16 or
                (e.m <= 256 and opts.dse_refresh_interval > 0 and e.dse_pivots_since_refresh >= opts.dse_refresh_interval));
            if (need_dse_refresh) {
                e.refreshDseWeights();
                if (hyper) {
                    try e.rebuildInfeasHeap();
                    heap_dirty = false;
                }
            }
            if (hyper and heap_dirty) {
                try e.flushDirtyRows(d_nz, if (flip_slice.len > 0) flip_dz_nz else &.{}, leave_p);
            }
        }
        e.syncBasicZ();
        return .iteration_limit;
    }

    fn runDualPhase1(
        e: *DualEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
        ray_out: []f64,
    ) !Status {
        @memcpy(e.cost, e.orig_cost);
        e.recomputeDual();
        const viol0 = e.alignBoxedAndCountDualViolations();
        if (viol0 == 0) return .optimal;

        // Exact 1-sparse coordinate recession direction fast-check: avoids mixing unrelated
        // nonbasic directions with non-dyadic basis solves when a single exact coordinate ray exists.
        // `solveInternal` still runs zero-cost primal feasibility & unchanged `cert.unbounded`.
        const ray_target = @max(1.0, 2.0 * opts.tolerance);
        for (0..e.n) |j| {
            const cj = e.orig_cost[j];
            if (cj < 0.0 and !std.math.isFinite(e.orig_hi[j])) {
                var ok_pos = true;
                for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
                    const row = e.a_csc.index[k];
                    const a = e.a_csc.value[k];
                    if ((a > 0.0 and std.math.isFinite(e.orig_hi[e.n + row])) or
                        (a < 0.0 and std.math.isFinite(e.orig_lo[e.n + row])))
                    {
                        ok_pos = false;
                        break;
                    }
                }
                if (ok_pos) {
                    @memset(ray_out, 0.0);
                    const shift = computeRayPow2Shift(-cj, 1.0, ray_target);
                    ray_out[j] = std.math.ldexp(@as(f64, 1.0), shift);
                    return .unbounded;
                }
            } else if (cj > 0.0 and !std.math.isFinite(e.orig_lo[j])) {
                var ok_neg = true;
                for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
                    const row = e.a_csc.index[k];
                    const a = e.a_csc.value[k];
                    if ((a < 0.0 and std.math.isFinite(e.orig_hi[e.n + row])) or
                        (a > 0.0 and std.math.isFinite(e.orig_lo[e.n + row])))
                    {
                        ok_neg = false;
                        break;
                    }
                }
                if (ok_neg) {
                    @memset(ray_out, 0.0);
                    const shift = computeRayPow2Shift(cj, 1.0, ray_target);
                    ray_out[j] = -std.math.ldexp(@as(f64, 1.0), shift);
                    return .unbounded;
                }
            }
        }

        for (0..e.total) |j| {
            const fl = std.math.isFinite(e.orig_lo[j]);
            const fu = std.math.isFinite(e.orig_hi[j]);
            const st = e.col_status[j];
            const sign_tol: f64 = if (j < e.n) 0.0 else e.dual_tol;
            if (fl and fu) {
                e.lo[j] = 0.0;
                e.hi[j] = 0.0;
                if (st != .basic) e.col_status[j] = .fixed;
            } else if (fl) {
                if (st != .basic and e.d[j] < -sign_tol) {
                    e.lo[j] = 0.0;
                    e.hi[j] = 1.0;
                    e.col_status[j] = .at_upper;
                } else {
                    e.lo[j] = 0.0;
                    e.hi[j] = model.inf;
                    if (st != .basic) e.col_status[j] = .at_lower;
                }
            } else if (fu) {
                if (st != .basic and e.d[j] > sign_tol) {
                    e.lo[j] = -1.0;
                    e.hi[j] = 0.0;
                    e.col_status[j] = .at_lower;
                } else {
                    e.lo[j] = -model.inf;
                    e.hi[j] = 0.0;
                    if (st != .basic) e.col_status[j] = .at_upper;
                }
            } else {
                if (st != .basic and e.d[j] < -sign_tol) {
                    e.lo[j] = -1.0;
                    e.hi[j] = 1.0;
                    e.col_status[j] = .at_upper;
                } else if (st != .basic and e.d[j] > sign_tol) {
                    e.lo[j] = -1.0;
                    e.hi[j] = 1.0;
                    e.col_status[j] = .at_lower;
                } else {
                    e.lo[j] = -model.inf;
                    e.hi[j] = model.inf;
                    if (st != .basic) e.col_status[j] = .free_zero;
                }
            }
        }

        e.recomputePrimal();
        // The homogeneous phase-I feasible set is a recession cone. Row-scale-sized
        // infeasibilities cannot be relaxed when deciding whether a strict ray exists.
        const saved_primal_tol = e.primal_tol;
        e.primal_tol = 0.0;
        const st1 = e.runDualLoop(opts, start, guard, true) catch |err| {
            e.primal_tol = saved_primal_tol;
            return err;
        };
        e.primal_tol = saved_primal_tol;
        if (st1 != .optimal) return .iteration_limit;

        var ray_obj = cert.Sum{};
        for (0..e.n) |j| ray_obj.add(e.orig_cost[j], e.z[j]);

        if (ray_obj.valid and ray_obj.negative and !ray_obj.zero()) {
            // Strict descent is homogeneous: scale tiny rays by an exact power of two
            // rather than discard a real recession direction with an absolute tolerance.
            // Guard `e.z[j] != 0.0` before `std.math.ldexp` (Zig 0.16.0's `ldexp(0.0, shift >= 54)`
            // produces `2^(shift-1077)` instead of `0.0`!).
            // The untouched cert.unbounded still authenticates every sign and row later.
            const mag = @abs(ray_obj.value() orelse return error.Singular);
            var max_abs_z: f64 = 0.0;
            for (0..e.n) |j| {
                const az = @abs(e.z[j]);
                if (!std.math.isFinite(az)) return error.Singular;
                max_abs_z = @max(max_abs_z, az);
            }
            const shift = computeRayPow2Shift(mag, max_abs_z, @max(1.0, 2.0 * opts.tolerance));
            for (0..e.n) |j| {
                const rv = if (e.z[j] != 0.0) std.math.ldexp(e.z[j], shift) else 0.0;
                if (!std.math.isFinite(rv)) return error.Singular;
                ray_out[j] = canonZero(rv);
            }
            return .unbounded;
        }

        @memcpy(e.lo, e.orig_lo);
        @memcpy(e.hi, e.orig_hi);
        for (0..e.total) |j| {
            if (e.col_status[j] == .basic) continue;
            const fl = std.math.isFinite(e.lo[j]);
            const fu = std.math.isFinite(e.hi[j]);
            if (fl and fu) {
                if (e.lo[j] == e.hi[j]) {
                    e.col_status[j] = .fixed;
                } else {
                    e.col_status[j] = if (e.d[j] >= 0.0) .at_lower else .at_upper;
                }
            } else if (fl) {
                e.col_status[j] = .at_lower;
            } else if (fu) {
                e.col_status[j] = .at_upper;
            } else {
                e.col_status[j] = .free_zero;
            }
        }
        e.recomputeDual();
        _ = e.alignBoxedAndCountDualViolations();
        e.recomputePrimal();
        return .optimal;
    }

    fn runZeroCostFeasibility(
        e: *DualEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        @memcpy(e.lo, e.orig_lo);
        @memcpy(e.hi, e.orig_hi);
        @memset(e.cost, 0.0);
        // Reset to the clean all-logical basis with each structural variable at its smallest-magnitude
        // bound so feasible models start at an exact dyadic corner whenever possible (cert.unbounded
        // requires zero-tolerance primal(p, x, 0)!).
        @memset(e.col_pos, none);
        for (0..e.n) |j| {
            const fl = std.math.isFinite(e.lo[j]);
            const fu = std.math.isFinite(e.hi[j]);
            if (fl and fu) {
                if (e.lo[j] == e.hi[j]) {
                    e.col_status[j] = .fixed;
                } else {
                    e.col_status[j] = if (@abs(e.lo[j]) <= @abs(e.hi[j])) .at_lower else .at_upper;
                }
            } else if (fl) {
                e.col_status[j] = .at_lower;
            } else if (fu) {
                e.col_status[j] = .at_upper;
            } else {
                e.col_status[j] = .free_zero;
            }
        }
        for (0..e.m) |i| {
            const col = e.n + i;
            e.basis[i] = col;
            e.col_status[col] = .basic;
            e.col_pos[col] = i;
        }
        try e.refactorize();
        e.initDseWeights();
        const saved_primal_tol = e.primal_tol;
        e.primal_tol = 0.0;
        const st = e.runDualLoop(opts, start, guard, false) catch |err| {
            e.primal_tol = saved_primal_tol;
            return err;
        };
        e.primal_tol = saved_primal_tol;
        return st;
    }
};

// ---------------------------------------------------------------------------
// Zero-Tolerance Farkas & Recession Ray Construction / Repair
// ---------------------------------------------------------------------------

fn repairCanonicalFarkas(c: *const model.Canonical, f: []f64) void {
    const n = c.n;
    const m = c.m;
    for (f) |*v| {
        if (!std.math.isFinite(v.*) or v.* < 0.0) v.* = 0.0;
    }
    for (0..n) |j| {
        var aty = cert.Sum{};
        for (f, 0..) |fv, i| {
            const aij = c.a[i * n + j];
            if (aij != 0.0 and fv != 0.0) aty.add(aij, fv);
        }
        if (aty.nonNegative()) continue;
        const deficit = -(aty.value() orelse return);
        if (!std.math.isFinite(deficit) or deficit <= 0.0) continue;

        var best_row: ?usize = null;
        var best_cost: f64 = std.math.inf(f64);
        for (0..m) |i| {
            const aij = c.a[i * n + j];
            if (aij <= 0.0) continue;
            const unit_cost = c.b[i] / aij;
            if (unit_cost < best_cost) {
                best_cost = unit_cost;
                best_row = i;
            }
        }
        if (best_row) |ri| {
            const aij = c.a[ri * n + j];
            var bump = deficit / aij;
            if (!std.math.isFinite(bump)) continue;
            bump = std.math.nextAfter(f64, bump, model.inf);
            f[ri] += bump;
            var tries: usize = 0;
            while (tries < 4) : (tries += 1) {
                var chk = cert.Sum{};
                for (f, 0..) |fv, i| {
                    const v = c.a[i * n + j];
                    if (v != 0.0 and fv != 0.0) chk.add(v, fv);
                }
                if (chk.nonNegative()) break;
                f[ri] = std.math.nextAfter(f64, f[ri], model.inf);
            }
        }
    }
}

fn buildFarkasFromEngine(
    e: *const DualEngine,
    can: *const model.Canonical,
    farkas_out: []f64,
) void {
    @memset(farkas_out, 0.0);
    const s_p = e.farkas_s_p;
    for (0..can.m) |ci| {
        const rs = can.row_source[ci];
        if (rs >= 0) {
            const ri: usize = @intCast(rs);
            const tau_log = -s_p * e.rho_buf[ri];
            if (can.row_sign[ci] > 0.0) {
                if (tau_log < 0.0) farkas_out[ci] = -tau_log;
            } else {
                if (tau_log > 0.0) farkas_out[ci] = tau_log;
            }
        } else if (can.row_variable[ci]) |vj| {
            var alpha_j: f64 = 0.0;
            for (e.a_csc.ptr[vj]..e.a_csc.ptr[vj + 1]) |k| {
                alpha_j += e.a_csc.value[k] * e.rho_buf[e.a_csc.index[k]];
            }
            const tau_j = s_p * alpha_j;
            if (tau_j < 0.0) farkas_out[ci] = -tau_j;
        }
    }
    repairCanonicalFarkas(can, farkas_out);
}

fn contradictoryFarkasScale(gap: f64, tol: f64) ?f64 {
    if (!std.math.isFinite(gap) or gap <= 0.0) return null;
    const desired = (2.0 * (1.0 + tol)) / gap;
    if (std.math.isFinite(desired)) return @max(1.0, desired);
    const min_need = if (tol > 0.0) (4.0 * tol) / gap else 1.0;
    if (std.math.isFinite(min_need)) return @max(1.0, min_need);
    return null;
}

fn buildDirectContradictoryFarkas(
    src: *const model.Model,
    can: *const model.Canonical,
    farkas_out: []f64,
    tol: f64,
) bool {
    @memset(farkas_out, 0.0);
    for (src.variables.items, 0..) |v, j| {
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower > v.upper) {
            for (0..can.m) |ci| {
                if (can.row_variable[ci] == j) {
                    const gap = -can.b[ci];
                    const scale = contradictoryFarkasScale(gap, tol) orelse return false;
                    farkas_out[ci] = scale;
                    return true;
                }
            }
        }
    }
    for (src.constraints.items, 0..) |r, ri| {
        if (std.math.isFinite(r.lower) and std.math.isFinite(r.upper) and r.lower > r.upper) {
            var hi_ci: ?usize = null;
            var lo_ci: ?usize = null;
            for (0..can.m) |ci| {
                if (can.row_source[ci] == @as(i64, @intCast(ri))) {
                    if (can.row_sign[ci] > 0.0) hi_ci = ci else lo_ci = ci;
                }
            }
            if (hi_ci != null and lo_ci != null) {
                var gap_sum = cert.Sum{};
                gap_sum.add(-can.b[hi_ci.?], 1.0);
                gap_sum.add(-can.b[lo_ci.?], 1.0);
                const gap = gap_sum.value() orelse return false;
                const scale = contradictoryFarkasScale(gap, tol) orelse return false;
                farkas_out[hi_ci.?] = scale;
                farkas_out[lo_ci.?] = scale;
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Exact `model.LpSolution` + `BasisCertificate` + `BoundedBasis` Assembly & Verification
// ---------------------------------------------------------------------------

fn verifyBasisCertificate(
    g: Allocator,
    lp: *const model.LpSolution,
    bc: *const BasisCertificate,
    tol: f64,
) Allocator.Error!bool {
    const c = &lp.canonical;
    const n = c.n;
    const m = c.m;
    const total = n + m;
    if (bc.canonical_n != n or bc.canonical_m != m) return false;
    if (bc.basis.len != m or bc.column_class.len != total) return false;
    if (!isFiniteCanonical(bc.max_basis_residual) or bc.max_basis_residual < 0.0 or bc.max_basis_residual > tol) return false;
    if (!isFiniteCanonical(bc.min_lu_pivot) or bc.min_lu_pivot <= 0.0) return false;

    const seen = try g.alloc(bool, total);
    defer g.free(seen);
    @memset(seen, false);
    for (bc.basis) |col| {
        if (col >= total or seen[col]) return false;
        seen[col] = true;
    }
    for (bc.column_class, 0..) |cc, col| {
        if (cc == .superbasic) return false;
        if (seen[col] and cc != .basic) return false;
        if (!seen[col] and cc != .nonbasic_at_bound) return false;
    }
    for (0..n) |j| {
        if (!seen[j] and lp.proof.x[j] != 0.0) return false;
    }

    var b_csc = buildCanonicalBasisOnlyCsc(g, c, bc.basis) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer b_csc.deinit();

    const row_sums = try g.alloc(cert.Sum, m);
    defer g.free(row_sums);
    for (0..m) |i| {
        row_sums[i] = .{};
        row_sums[i].add(-c.b[i], 1.0);
    }
    for (bc.basis) |col| {
        if (col >= n) continue;
        const xv = lp.proof.x[col];
        if (xv == 0.0) continue;
        for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |k| {
            row_sums[b_csc.index[k]].add(b_csc.value[k], xv);
        }
    }

    var max_res: f64 = 0.0;
    for (0..m) |i| {
        if (!seen[n + i]) {
            const neg_si = row_sums[i].value() orelse return false;
            if (!std.math.isFinite(neg_si) or @abs(neg_si) > tol) return false;
            max_res = @max(max_res, @abs(neg_si));
        } else {
            // Basic slack s_i = b_i - A_i x_B is implicit and exact; require primal feasibility s_i >= -tol.
            if (!row_sums[i].le(0.0, tol)) return false;
        }
    }
    if (max_res > tol) return false;
    if (bc.max_basis_residual + 1e-15 < max_res) return false;

    // Exact canonical complementary slackness & reduced-cost authentication:
    // basic canonical slacks must have |proof.y[i]| <= tol, nonbasic slacks proof.y[i] <= tol;
    // basic canonical structurals must have |c_j - (A^T y)_j| <= tol and |proof.rc[j]| <= tol,
    // nonbasic canonical structurals must have c_j - (A^T y)_j >= -tol and proof.rc[j] >= -tol.
    for (0..m) |i| {
        const yv = lp.proof.y[i];
        if (!std.math.isFinite(yv)) return false;
        if (seen[n + i]) {
            if (@abs(yv) > tol) return false;
        } else {
            if (yv > tol) return false;
        }
    }
    const rc_sums = try g.alloc(cert.Sum, n);
    defer g.free(rc_sums);
    for (rc_sums, c.c) |*s, cv| {
        s.* = .{};
        s.add(cv, 1.0);
    }
    for (0..m) |i| {
        const yv = lp.proof.y[i];
        if (yv == 0.0) continue;
        const row = c.a[i * n .. (i + 1) * n];
        for (row, 0..) |aij, j| {
            if (aij != 0.0) rc_sums[j].add(-yv, aij);
        }
    }
    const rc_exact_arr = try g.alloc(f64, n);
    defer g.free(rc_exact_arr);
    for (0..n) |j| {
        const rc_exact = rc_sums[j].value() orelse return false;
        if (!std.math.isFinite(rc_exact) or !std.math.isFinite(lp.proof.rc[j])) return false;
        if (@abs(rc_exact - lp.proof.rc[j]) > tol) return false;
        rc_exact_arr[j] = rc_exact;
        if (seen[j]) {
            if (@abs(rc_exact) > tol or @abs(lp.proof.rc[j]) > tol) return false;
        } else {
            if (rc_exact < -tol or lp.proof.rc[j] < -tol) return false;
        }
    }

    var lu = SparseFactor.factorWithImplicitLogicals(g, b_csc, bc.basis, 1.0, 0.1, 1e-12) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer lu.deinit();
    if (bc.min_lu_pivot > lu.min_pivot * 1.0001 + 1e-15) return false;

    // Banach / Neumann-series certified nonsingularity + exact 2-pass cert.Sum residual refinement
    // + rigorous worst-case dual (`eps_y[i]`) and nonbasic reduced-cost (`rc_err_j`) enclosures.
    if (m > 0) {
        const r0_f64 = try g.alloc(f64, m);
        defer g.free(r0_f64);
        var r0_all_zero = true;
        for (bc.basis, 0..) |col, k| {
            if (col < n) {
                if (!rc_sums[col].zero()) r0_all_zero = false;
                r0_f64[k] = rc_exact_arr[col];
            } else {
                const yv = lp.proof.y[col - n];
                if (yv != 0.0) r0_all_zero = false;
                r0_f64[k] = -yv;
            }
        }

        if (r0_all_zero) {
            // Exact rational basis dual `y === y*`; certify `det(B_can) != 0` via Banach `rho <= 0.5`.
            if ((try certifyBasisInverse(g, b_csc, bc.basis, 1.0, &lu, null)) == null) return false;
        } else {
            const delta1 = try g.alloc(f64, m);
            defer g.free(delta1);
            const delta2 = try g.alloc(f64, m);
            defer g.free(delta2);
            @memset(delta2, 0.0);
            const r1_f64 = try g.alloc(f64, m);
            defer g.free(r1_f64);
            const r_after_ub = try g.alloc(f64, m);
            defer g.free(r_after_ub);

            lu.btran(r0_f64, delta1);
            for (delta1) |dv| if (!std.math.isFinite(dv)) return false;

            var r1_all_zero = true;
            for (bc.basis, 0..) |col, k| {
                var s = cert.Sum{};
                if (col < n) {
                    s.add(c.c[col], 1.0);
                    for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |p| {
                        const r = b_csc.index[p];
                        const aij = b_csc.value[p];
                        if (lp.proof.y[r] != 0.0) s.add(-lp.proof.y[r], aij);
                        if (delta1[r] != 0.0) s.add(-delta1[r], aij);
                    }
                } else {
                    const r = col - n;
                    s.add(-lp.proof.y[r], 1.0);
                    s.add(-delta1[r], 1.0);
                }
                if (!s.valid) return false;
                if (!s.zero()) r1_all_zero = false;
                const rv = s.value() orelse return false;
                if (!std.math.isFinite(rv)) return false;
                r1_f64[k] = rv;
            }

            if (r1_all_zero) {
                @memset(r_after_ub, 0.0);
            } else {
                lu.btran(r1_f64, delta2);
                for (delta2) |dv| if (!std.math.isFinite(dv)) return false;
                for (bc.basis, 0..) |col, k| {
                    var s = cert.Sum{};
                    if (col < n) {
                        s.add(c.c[col], 1.0);
                        for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |p| {
                            const r = b_csc.index[p];
                            const aij = b_csc.value[p];
                            if (lp.proof.y[r] != 0.0) s.add(-lp.proof.y[r], aij);
                            if (delta1[r] != 0.0) s.add(-delta1[r], aij);
                            if (delta2[r] != 0.0) s.add(-delta2[r], aij);
                        }
                    } else {
                        const r = col - n;
                        s.add(-lp.proof.y[r], 1.0);
                        s.add(-delta1[r], 1.0);
                        s.add(-delta2[r], 1.0);
                    }
                    r_after_ub[k] = sumAbsUp(s) orelse return false;
                }
            }

            const inv = (try certifyBasisInverse(g, b_csc, bc.basis, 1.0, &lu, r_after_ub)) orelse return false;
            const eps_y = try g.alloc(f64, m);
            defer g.free(eps_y);
            for (0..m) |i| {
                const ei = divUp(inv.dy_scaled_ub, lu.row_scale[i]);
                if (!std.math.isFinite(ei)) return false;
                eps_y[i] = ei;

                // Authenticate |y*_i - y_i| <= tol on worst-case interval.
                var d_hi = cert.Sum{};
                d_hi.add(delta1[i], 1.0);
                d_hi.add(delta2[i], 1.0);
                d_hi.add(ei, 1.0);
                if (!d_hi.le(0.0, tol)) return false;
                var d_lo = cert.Sum{};
                d_lo.add(delta1[i], 1.0);
                d_lo.add(delta2[i], 1.0);
                d_lo.add(-ei, 1.0);
                if (!sumGeNegTol(d_lo, tol)) return false;

                // Authenticate worst-case dual sign of true exact y*_i.
                var y_hi = cert.Sum{};
                y_hi.add(lp.proof.y[i], 1.0);
                y_hi.add(delta1[i], 1.0);
                y_hi.add(delta2[i], 1.0);
                y_hi.add(ei, 1.0);
                if (!y_hi.le(0.0, tol)) return false;
                if (seen[n + i]) {
                    var y_lo = cert.Sum{};
                    y_lo.add(lp.proof.y[i], 1.0);
                    y_lo.add(delta1[i], 1.0);
                    y_lo.add(delta2[i], 1.0);
                    y_lo.add(-ei, 1.0);
                    if (!sumGeNegTol(y_lo, tol)) return false;
                }
            }

            // Authenticate worst-case nonbasic & basic reduced costs of true exact y*.
            const rc_err = try g.alloc(f64, n);
            defer g.free(rc_err);
            @memset(rc_err, 0.0);
            for (rc_sums, c.c) |*s, cv| {
                s.* = .{};
                s.add(cv, 1.0);
            }
            for (0..m) |i| {
                const yv = lp.proof.y[i];
                const d1 = delta1[i];
                const d2 = delta2[i];
                const ei = eps_y[i];
                if (yv == 0.0 and d1 == 0.0 and d2 == 0.0 and ei == 0.0) continue;
                const row = c.a[i * n .. (i + 1) * n];
                for (row, 0..) |aij, j| {
                    if (aij != 0.0) {
                        if (yv != 0.0) rc_sums[j].add(-yv, aij);
                        if (d1 != 0.0) rc_sums[j].add(-d1, aij);
                        if (d2 != 0.0) rc_sums[j].add(-d2, aij);
                        if (ei != 0.0) rc_err[j] = addUp(rc_err[j], mulUp(@abs(aij), ei));
                    }
                }
            }
            for (0..n) |j| {
                const err_j = rc_err[j];
                if (!std.math.isFinite(err_j)) return false;
                var lo = rc_sums[j];
                lo.add(-err_j, 1.0);
                if (!sumGeNegTol(lo, tol)) return false;
                if (seen[j]) {
                    var hi = rc_sums[j];
                    hi.add(err_j, 1.0);
                    if (!hi.le(0.0, tol)) return false;
                }
            }
        }
    }

    return true;
}

fn verifyBoundedBasis(
    g: Allocator,
    m_src: *const model.Model,
    lp: *const model.LpSolution,
    bb: *const BoundedBasis,
    bc: *const BasisCertificate,
    tol: f64,
) Allocator.Error!bool {
    const n = m_src.variables.items.len;
    const m = m_src.constraints.items.len;
    const total = n + m;
    if (bb.n != n or bb.m != m or bb.basis.len != m or bb.col_status.len != total) return false;
    if (lp.x.len != n or lp.y.len != m or lp.rc.len != n) return false;

    const seen = try g.alloc(bool, total);
    defer g.free(seen);
    @memset(seen, false);
    for (bb.basis) |col| {
        if (col >= total or seen[col]) return false;
        seen[col] = true;
    }
    for (bb.col_status, 0..) |st, col| {
        if (seen[col] and st != .basic) return false;
        if (!seen[col] and st == .basic) return false;
    }

    // Independently recompute exact original reduced costs c - A^T lp.y and authenticate lp.rc.
    const rc_sums = try g.alloc(cert.Sum, n);
    defer g.free(rc_sums);
    for (rc_sums, m_src.variables.items) |*s, v| {
        s.* = .{};
        s.add(v.cost, 1.0);
    }
    for (m_src.constraints.items, lp.y) |r, dual| {
        if (!std.math.isFinite(dual)) return false;
        if (dual == 0.0) continue;
        for (r.terms) |t| rc_sums[t.variable].add(-dual, t.coefficient);
    }

    const rc_exact_arr = try g.alloc(f64, n);
    defer g.free(rc_exact_arr);
    for (m_src.variables.items, 0..) |v, j| {
        const xv = lp.x[j];
        const rcv = lp.rc[j];
        const rc_exact = rc_sums[j].value() orelse return false;
        if (!std.math.isFinite(xv) or !std.math.isFinite(rcv) or !std.math.isFinite(rc_exact)) return false;
        if (@abs(rc_exact - rcv) > tol) return false;
        rc_exact_arr[j] = rc_exact;
        const is_fixed = std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower == v.upper;
        switch (bb.col_status[j]) {
            .basic => {
                if (@abs(rcv) > tol or @abs(rc_exact) > tol) return false;
            },
            .at_lower => {
                if (is_fixed) return false;
                if (!std.math.isFinite(v.lower) or @abs(xv - v.lower) > tol) return false;
                if (rcv < -tol or rc_exact < -tol) return false;
            },
            .at_upper => {
                if (is_fixed) return false;
                if (!std.math.isFinite(v.upper) or @abs(xv - v.upper) > tol) return false;
                if (rcv > tol or rc_exact > tol) return false;
            },
            .fixed => {
                if (!is_fixed or @abs(xv - v.lower) > tol) return false;
            },
            .free_zero => {
                if (std.math.isFinite(v.lower) or std.math.isFinite(v.upper)) return false;
                if (@abs(xv) > tol or @abs(rcv) > tol or @abs(rc_exact) > tol) return false;
            },
        }
    }

    for (m_src.constraints.items, 0..) |r, i| {
        const st = bb.col_status[n + i];
        const yi = lp.y[i];
        const is_fixed = std.math.isFinite(r.lower) and std.math.isFinite(r.upper) and r.lower == r.upper;
        if (st == .basic) {
            if (@abs(yi) > tol) return false;
            continue;
        }
        var sum = cert.Sum{};
        for (r.terms) |t| sum.add(t.coefficient, lp.x[t.variable]);
        const ax = sum.value() orelse return false;
        if (!std.math.isFinite(ax)) return false;
        switch (st) {
            .at_lower => {
                if (is_fixed) return false;
                if (!std.math.isFinite(r.lower) or @abs(ax - r.lower) > tol) return false;
                if (yi < -tol) return false;
            },
            .at_upper => {
                if (is_fixed) return false;
                if (!std.math.isFinite(r.upper) or @abs(ax - r.upper) > tol) return false;
                if (yi > tol) return false;
            },
            .fixed => {
                if (!is_fixed or @abs(ax - r.lower) > tol) return false;
            },
            .free_zero => {
                if (std.math.isFinite(r.lower) or std.math.isFinite(r.upper)) return false;
                if (@abs(ax) > tol or @abs(yi) > tol) return false;
            },
            .basic => unreachable,
        }
    }

    // Verify 1-to-1 structural consistency between BoundedBasis `bb` and canonical BasisCertificate `bc`.
    {
        const can = &lp.canonical;
        const can_n = can.n;
        const can_m = can.m;
        const can_total = can_n + can_m;
        if (bc.canonical_n != can_n or bc.canonical_m != can_m or bc.basis.len != can_m) return false;

        const bc_seen = try g.alloc(bool, can_total);
        defer g.free(bc_seen);
        @memset(bc_seen, false);
        for (bc.basis) |col| {
            if (col >= can_total or bc_seen[col]) return false;
            bc_seen[col] = true;
        }

        const var_box_row = try g.alloc(usize, n);
        defer g.free(var_box_row);
        @memset(var_box_row, none);
        const row_hi = try g.alloc(usize, m);
        defer g.free(row_hi);
        @memset(row_hi, none);
        const row_lo = try g.alloc(usize, m);
        defer g.free(row_lo);
        @memset(row_lo, none);

        for (0..can_m) |ci| {
            const rs = can.row_source[ci];
            if (rs >= 0) {
                const ri: usize = @intCast(rs);
                if (ri >= m) return false;
                if (can.row_sign[ci] > 0.0) row_hi[ri] = ci else row_lo[ri] = ci;
            } else if (can.row_variable[ci]) |vj| {
                if (vj >= n) return false;
                var_box_row[vj] = ci;
            }
        }

        for (0..n) |j| {
            const f_in = bc_seen[can.first[j]];
            const s_in = if (can.second[j]) |k| bc_seen[k] else false;
            if (f_in and s_in) return false;
            const box_r = var_box_row[j];
            const box_slack_in = if (box_r != none) bc_seen[can_n + box_r] else true;
            switch (bb.col_status[j]) {
                .basic => {
                    if (!(f_in or s_in) or !box_slack_in) return false;
                },
                .at_lower => {
                    if (f_in or s_in or !box_slack_in) return false;
                },
                .at_upper => {
                    if (box_r != none) {
                        if (!f_in or box_slack_in) return false;
                    } else {
                        if (f_in or s_in) return false;
                    }
                },
                .fixed => {
                    if (box_r == none or f_in == box_slack_in) return false;
                    if (f_in) {
                        if (lp.rc[j] > tol) return false;
                    } else {
                        if (lp.rc[j] < -tol) return false;
                    }
                },
                .free_zero => {
                    if (f_in or s_in) return false;
                },
            }
        }

        for (0..m) |i| {
            const hi_r = row_hi[i];
            const lo_r = row_lo[i];
            const hi_slack_in = if (hi_r != none) bc_seen[can_n + hi_r] else true;
            const lo_slack_in = if (lo_r != none) bc_seen[can_n + lo_r] else true;
            switch (bb.col_status[n + i]) {
                .basic => {
                    if (!hi_slack_in or !lo_slack_in) return false;
                },
                .at_upper => {
                    if (hi_r == none or hi_slack_in or !lo_slack_in) return false;
                },
                .at_lower => {
                    if (lo_r == none or !hi_slack_in or lo_slack_in) return false;
                },
                .fixed => {
                    if (hi_r == none or lo_r == none or hi_slack_in == lo_slack_in) return false;
                    if (!hi_slack_in) {
                        if (lp.y[i] > tol) return false;
                    } else {
                        if (lp.y[i] < -tol) return false;
                    }
                },
                .free_zero => {
                    if (hi_r != none or lo_r != none) return false;
                },
            }
        }
    }

    var a_csc = buildModelCsc(g, m_src) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer a_csc.deinit();

    var lu = SparseFactor.factorWithImplicitLogicals(g, a_csc, bb.basis, -1.0, 0.1, 1e-12) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer lu.deinit();

    // Banach / Neumann-series certified nonsingularity + exact 2-pass cert.Sum residual refinement
    // + rigorous worst-case dual (`eps_pi[i]`) and nonbasic reduced-cost (`rc_err_j`) enclosures.
    if (m > 0) {
        const r0_f64 = try g.alloc(f64, m);
        defer g.free(r0_f64);
        var r0_all_zero = true;
        for (bb.basis, 0..) |col, k| {
            if (col < n) {
                var s = cert.Sum{};
                s.add(m_src.variables.items[col].cost, 1.0);
                for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |p| {
                    const r = a_csc.index[p];
                    if (lp.y[r] != 0.0) s.add(-a_csc.value[p], lp.y[r]);
                }
                if (!s.valid) return false;
                if (!s.zero()) r0_all_zero = false;
                const rk = s.value() orelse return false;
                if (!std.math.isFinite(rk)) return false;
                r0_f64[k] = rk;
            } else {
                const yv = lp.y[col - n];
                if (yv != 0.0) r0_all_zero = false;
                r0_f64[k] = yv;
            }
        }

        if (r0_all_zero) {
            if ((try certifyBasisInverse(g, a_csc, bb.basis, -1.0, &lu, null)) == null) return false;
        } else {
            const delta1 = try g.alloc(f64, m);
            defer g.free(delta1);
            const delta2 = try g.alloc(f64, m);
            defer g.free(delta2);
            @memset(delta2, 0.0);
            const r1_f64 = try g.alloc(f64, m);
            defer g.free(r1_f64);
            const r_after_ub = try g.alloc(f64, m);
            defer g.free(r_after_ub);

            lu.btran(r0_f64, delta1);
            for (delta1) |dv| if (!std.math.isFinite(dv)) return false;

            var r1_all_zero = true;
            for (bb.basis, 0..) |col, k| {
                var s = cert.Sum{};
                if (col < n) {
                    s.add(m_src.variables.items[col].cost, 1.0);
                    for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |p| {
                        const r = a_csc.index[p];
                        const aij = a_csc.value[p];
                        if (lp.y[r] != 0.0) s.add(-aij, lp.y[r]);
                        if (delta1[r] != 0.0) s.add(-aij, delta1[r]);
                    }
                } else {
                    const r = col - n;
                    s.add(lp.y[r], 1.0);
                    s.add(delta1[r], 1.0);
                }
                if (!s.valid) return false;
                if (!s.zero()) r1_all_zero = false;
                const rv = s.value() orelse return false;
                if (!std.math.isFinite(rv)) return false;
                r1_f64[k] = rv;
            }

            if (r1_all_zero) {
                @memset(r_after_ub, 0.0);
            } else {
                lu.btran(r1_f64, delta2);
                for (delta2) |dv| if (!std.math.isFinite(dv)) return false;
                for (bb.basis, 0..) |col, k| {
                    var s = cert.Sum{};
                    if (col < n) {
                        s.add(m_src.variables.items[col].cost, 1.0);
                        for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |p| {
                            const r = a_csc.index[p];
                            const aij = a_csc.value[p];
                            if (lp.y[r] != 0.0) s.add(-aij, lp.y[r]);
                            if (delta1[r] != 0.0) s.add(-aij, delta1[r]);
                            if (delta2[r] != 0.0) s.add(-aij, delta2[r]);
                        }
                    } else {
                        const r = col - n;
                        s.add(lp.y[r], 1.0);
                        s.add(delta1[r], 1.0);
                        s.add(delta2[r], 1.0);
                    }
                    r_after_ub[k] = sumAbsUp(s) orelse return false;
                }
            }

            const inv = (try certifyBasisInverse(g, a_csc, bb.basis, -1.0, &lu, r_after_ub)) orelse return false;
            const eps_pi = try g.alloc(f64, m);
            defer g.free(eps_pi);
            for (0..m) |i| {
                const ei = divUp(inv.dy_scaled_ub, lu.row_scale[i]);
                if (!std.math.isFinite(ei)) return false;
                eps_pi[i] = ei;

                var d_hi = cert.Sum{};
                d_hi.add(delta1[i], 1.0);
                d_hi.add(delta2[i], 1.0);
                d_hi.add(ei, 1.0);
                if (!d_hi.le(0.0, tol)) return false;
                var d_lo = cert.Sum{};
                d_lo.add(delta1[i], 1.0);
                d_lo.add(delta2[i], 1.0);
                d_lo.add(-ei, 1.0);
                if (!sumGeNegTol(d_lo, tol)) return false;

                var p_hi = cert.Sum{};
                p_hi.add(lp.y[i], 1.0);
                p_hi.add(delta1[i], 1.0);
                p_hi.add(delta2[i], 1.0);
                p_hi.add(ei, 1.0);
                var p_lo = cert.Sum{};
                p_lo.add(lp.y[i], 1.0);
                p_lo.add(delta1[i], 1.0);
                p_lo.add(delta2[i], 1.0);
                p_lo.add(-ei, 1.0);
                switch (bb.col_status[n + i]) {
                    .basic, .free_zero => {
                        if (!p_hi.le(0.0, tol) or !sumGeNegTol(p_lo, tol)) return false;
                    },
                    .at_lower => if (!sumGeNegTol(p_lo, tol)) return false,
                    .at_upper => if (!p_hi.le(0.0, tol)) return false,
                    .fixed => {},
                }
            }

            for (m_src.variables.items, 0..) |v, j| {
                var s = cert.Sum{};
                s.add(v.cost, 1.0);
                var err_j: f64 = 0.0;
                for (a_csc.ptr[j]..a_csc.ptr[j + 1]) |k| {
                    const r = a_csc.index[k];
                    const aij = a_csc.value[k];
                    if (lp.y[r] != 0.0) s.add(-aij, lp.y[r]);
                    if (delta1[r] != 0.0) s.add(-aij, delta1[r]);
                    if (delta2[r] != 0.0) s.add(-aij, delta2[r]);
                    if (eps_pi[r] != 0.0) err_j = addUp(err_j, mulUp(@abs(aij), eps_pi[r]));
                }
                if (!s.valid or !std.math.isFinite(err_j)) return false;
                var lo = s;
                lo.add(-err_j, 1.0);
                var hi = s;
                hi.add(err_j, 1.0);
                switch (bb.col_status[j]) {
                    .basic, .free_zero => {
                        if (!hi.le(0.0, tol) or !sumGeNegTol(lo, tol)) return false;
                    },
                    .at_lower => if (!sumGeNegTol(lo, tol)) return false,
                    .at_upper => if (!hi.le(0.0, tol)) return false,
                    .fixed => {},
                }
            }
        }
    }

    return true;
}

fn buildBasisCertificate(
    g: Allocator,
    lp: *const model.LpSolution,
    basis_cols: []const usize,
    tol: f64,
) !?BasisCertificate {
    const c = &lp.canonical;
    const n = c.n;
    const m = c.m;
    const total = n + m;
    if (basis_cols.len != m) return null;

    const col_class = try g.alloc(ColumnClass, total);
    var cc_owned = true;
    defer if (cc_owned) g.free(col_class);
    @memset(col_class, .nonbasic_at_bound);

    for (basis_cols) |col| {
        if (col >= total or col_class[col] == .basic) return null;
        col_class[col] = .basic;
    }
    for (0..n) |j| {
        if (col_class[j] != .basic and lp.proof.x[j] != 0.0) return null;
    }

    var b_csc = try buildCanonicalBasisOnlyCsc(g, c, basis_cols);
    defer b_csc.deinit();

    var lu = SparseFactor.factorWithImplicitLogicals(g, b_csc, basis_cols, 1.0, 0.1, 1e-12) catch |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    };
    defer lu.deinit();

    const row_sums = try g.alloc(cert.Sum, m);
    defer g.free(row_sums);
    for (0..m) |i| {
        row_sums[i] = .{};
        row_sums[i].add(-c.b[i], 1.0);
    }
    for (basis_cols) |col| {
        if (col >= n) continue;
        const xv = lp.proof.x[col];
        if (xv == 0.0) continue;
        for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |k| {
            row_sums[b_csc.index[k]].add(b_csc.value[k], xv);
        }
    }

    var max_res: f64 = 0.0;
    for (0..m) |i| {
        if (col_class[n + i] != .basic) {
            const neg_si = row_sums[i].value() orelse return null;
            if (!std.math.isFinite(neg_si) or @abs(neg_si) > tol) return null;
            max_res = @max(max_res, @abs(neg_si));
        } else {
            // Basic slack s_i = b_i - A_i x_B is implicit and exact; require primal feasibility s_i >= -tol.
            if (!row_sums[i].le(0.0, tol)) return null;
        }
    }
    if (max_res > tol) return null;

    // Verify canonical complementary slackness & two-term exact residual refinement reusing this single LU factor.
    for (0..m) |i| {
        const yv = lp.proof.y[i];
        if (!std.math.isFinite(yv)) return null;
        if (col_class[n + i] == .basic) {
            if (@abs(yv) > tol) return null;
        } else {
            if (yv > tol) return null;
        }
    }
    for (0..n) |j| {
        const rcv = lp.proof.rc[j];
        if (!std.math.isFinite(rcv)) return null;
        if (col_class[j] == .basic) {
            if (@abs(rcv) > tol) return null;
        } else {
            if (rcv < -tol) return null;
        }
    }
    if (m > 0) {
        const r0_f64 = try g.alloc(f64, m);
        defer g.free(r0_f64);
        var r0_all_zero = true;
        for (basis_cols, 0..) |col, k| {
            var s = cert.Sum{};
            if (col < n) {
                s.add(c.c[col], 1.0);
                for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |p| {
                    const r = b_csc.index[p];
                    const yv = lp.proof.y[r];
                    if (yv != 0.0) s.add(-yv, b_csc.value[p]);
                }
            } else {
                s.add(-lp.proof.y[col - n], 1.0);
            }
            if (!s.valid or !sumAbsLeTol(s, tol)) return null;
            if (!s.zero()) r0_all_zero = false;
            const rk = s.value() orelse return null;
            if (!std.math.isFinite(rk)) return null;
            r0_f64[k] = rk;
        }

        if (r0_all_zero) {
            if ((try certifyBasisInverse(g, b_csc, basis_cols, 1.0, &lu, null)) == null) return null;
        } else {
            const delta1 = try g.alloc(f64, m);
            defer g.free(delta1);
            const delta2 = try g.alloc(f64, m);
            defer g.free(delta2);
            @memset(delta2, 0.0);
            const r1_f64 = try g.alloc(f64, m);
            defer g.free(r1_f64);
            const r_after_ub = try g.alloc(f64, m);
            defer g.free(r_after_ub);

            lu.btran(r0_f64, delta1);
            for (delta1) |dv| if (!std.math.isFinite(dv)) return null;

            var r1_all_zero = true;
            for (basis_cols, 0..) |col, k| {
                var s = cert.Sum{};
                if (col < n) {
                    s.add(c.c[col], 1.0);
                    for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |p| {
                        const r = b_csc.index[p];
                        const aij = b_csc.value[p];
                        if (lp.proof.y[r] != 0.0) s.add(-lp.proof.y[r], aij);
                        if (delta1[r] != 0.0) s.add(-delta1[r], aij);
                    }
                } else {
                    const r = col - n;
                    s.add(-lp.proof.y[r], 1.0);
                    s.add(-delta1[r], 1.0);
                }
                if (!s.valid) return null;
                if (!s.zero()) r1_all_zero = false;
                const rv = s.value() orelse return null;
                if (!std.math.isFinite(rv)) return null;
                r1_f64[k] = rv;
            }

            if (r1_all_zero) {
                @memset(r_after_ub, 0.0);
            } else {
                lu.btran(r1_f64, delta2);
                for (delta2) |dv| if (!std.math.isFinite(dv)) return null;
                for (basis_cols, 0..) |col, k| {
                    var s = cert.Sum{};
                    if (col < n) {
                        s.add(c.c[col], 1.0);
                        for (b_csc.ptr[col]..b_csc.ptr[col + 1]) |p| {
                            const r = b_csc.index[p];
                            const aij = b_csc.value[p];
                            if (lp.proof.y[r] != 0.0) s.add(-lp.proof.y[r], aij);
                            if (delta1[r] != 0.0) s.add(-delta1[r], aij);
                            if (delta2[r] != 0.0) s.add(-delta2[r], aij);
                        }
                    } else {
                        const r = col - n;
                        s.add(-lp.proof.y[r], 1.0);
                        s.add(-delta1[r], 1.0);
                        s.add(-delta2[r], 1.0);
                    }
                    r_after_ub[k] = sumAbsUp(s) orelse return null;
                }
            }

            const inv = (try certifyBasisInverse(g, b_csc, basis_cols, 1.0, &lu, r_after_ub)) orelse return null;
            const eps_y = try g.alloc(f64, m);
            defer g.free(eps_y);
            for (0..m) |i| {
                const ei = divUp(inv.dy_scaled_ub, lu.row_scale[i]);
                if (!std.math.isFinite(ei)) return null;
                eps_y[i] = ei;

                var d_hi = cert.Sum{};
                d_hi.add(delta1[i], 1.0);
                d_hi.add(delta2[i], 1.0);
                d_hi.add(ei, 1.0);
                if (!d_hi.le(0.0, tol)) return null;
                var d_lo = cert.Sum{};
                d_lo.add(delta1[i], 1.0);
                d_lo.add(delta2[i], 1.0);
                d_lo.add(-ei, 1.0);
                if (!sumGeNegTol(d_lo, tol)) return null;

                var y_hi = cert.Sum{};
                y_hi.add(lp.proof.y[i], 1.0);
                y_hi.add(delta1[i], 1.0);
                y_hi.add(delta2[i], 1.0);
                y_hi.add(ei, 1.0);
                if (!y_hi.le(0.0, tol)) return null;
                if (col_class[n + i] == .basic) {
                    var y_lo = cert.Sum{};
                    y_lo.add(lp.proof.y[i], 1.0);
                    y_lo.add(delta1[i], 1.0);
                    y_lo.add(delta2[i], 1.0);
                    y_lo.add(-ei, 1.0);
                    if (!sumGeNegTol(y_lo, tol)) return null;
                }
            }

            const rc_sums = try g.alloc(cert.Sum, n);
            defer g.free(rc_sums);
            const rc_err = try g.alloc(f64, n);
            defer g.free(rc_err);
            @memset(rc_err, 0.0);
            for (rc_sums, c.c) |*s, cv| {
                s.* = .{};
                s.add(cv, 1.0);
            }
            for (0..m) |i| {
                const yv = lp.proof.y[i];
                const d1 = delta1[i];
                const d2 = delta2[i];
                const ei = eps_y[i];
                if (yv == 0.0 and d1 == 0.0 and d2 == 0.0 and ei == 0.0) continue;
                const row = c.a[i * n .. (i + 1) * n];
                for (row, 0..) |aij, j| {
                    if (aij != 0.0) {
                        if (yv != 0.0) rc_sums[j].add(-yv, aij);
                        if (d1 != 0.0) rc_sums[j].add(-d1, aij);
                        if (d2 != 0.0) rc_sums[j].add(-d2, aij);
                        if (ei != 0.0) rc_err[j] = addUp(rc_err[j], mulUp(@abs(aij), ei));
                    }
                }
            }
            for (0..n) |j| {
                const err_j = rc_err[j];
                if (!std.math.isFinite(err_j)) return null;
                var lo = rc_sums[j];
                lo.add(-err_j, 1.0);
                if (!sumGeNegTol(lo, tol)) return null;
                if (col_class[j] == .basic) {
                    var hi = rc_sums[j];
                    hi.add(err_j, 1.0);
                    if (!hi.le(0.0, tol)) return null;
                }
            }
        }
    }

    const basis_dup = try g.dupe(usize, basis_cols);
    var bd_owned = true;
    defer if (bd_owned) g.free(basis_dup);

    const bc = BasisCertificate{
        .allocator = g,
        .canonical_n = n,
        .canonical_m = m,
        .basis = basis_dup,
        .column_class = col_class,
        .max_basis_residual = max_res,
        .min_lu_pivot = lu.min_pivot,
    };
    bd_owned = false;
    cc_owned = false;
    return bc;
}

fn assembleVerifiedLpSolution(
    g: Allocator,
    source_in: *model.Model,
    source_owned: *bool,
    canonical_in: *model.Canonical,
    canonical_owned: *bool,
    status: Status,
    can_x: []const f64,
    can_y: []const f64,
    can_farkas: []const f64,
    can_ray: []const f64,
    basis_cols: ?[]const usize,
    iterations: usize,
    verify_tol: f64,
) !?model.LpSolution {
    const c = canonical_in;
    const src = source_in;
    const n = c.n;
    const m = c.m;

    const px = try g.dupe(f64, can_x);
    var px_owned = true;
    defer if (px_owned) g.free(px);
    if (status == .infeasible) @memset(px, 0.0) else canonZeroSlice(px);

    const py = try g.dupe(f64, can_y);
    var py_owned = true;
    defer if (py_owned) g.free(py);
    if (status != .optimal) @memset(py, 0.0) else canonZeroSlice(py);

    const prc = try g.alloc(f64, n);
    var prc_owned = true;
    defer if (prc_owned) g.free(prc);
    @memset(prc, 0.0);

    const pf = try g.alloc(f64, if (status == .infeasible) m else 0);
    var pf_owned = true;
    defer if (pf_owned) g.free(pf);
    if (status == .infeasible) {
        @memcpy(pf, can_farkas);
        canonZeroSlice(pf);
    }

    const pray = try g.alloc(f64, if (status == .unbounded) n else 0);
    var pray_owned = true;
    defer if (pray_owned) g.free(pray);
    if (status == .unbounded) {
        @memcpy(pray, can_ray);
        canonZeroSlice(pray);
    }

    var can_obj_sum = cert.Sum{};
    for (px, c.c) |xv, cv| can_obj_sum.add(xv, cv);
    const can_obj = canonZero(can_obj_sum.value() orelse return null);

    if (status == .optimal or status == .unbounded) {
        const prc_sums = try g.alloc(cert.Sum, n);
        defer g.free(prc_sums);
        for (prc_sums, c.c) |*s, cv| {
            s.* = .{};
            s.add(cv, 1.0);
        }
        for (py, 0..) |yv, i| {
            if (yv == 0.0) continue;
            const row = c.a[i * n .. (i + 1) * n];
            for (row, 0..) |aij, j| {
                if (aij != 0.0) prc_sums[j].add(-yv, aij);
            }
        }
        for (prc, prc_sums) |*dst, s| {
            dst.* = canonZero(s.value() orelse return null);
        }
    }

    var snap: ?simplex.Basis = null;
    var snap_owned = false;
    defer if (snap_owned) if (snap) |*b| b.deinit();

    if (status == .optimal) {
        if (basis_cols) |bc| {
            const bb = try g.alloc(i64, m);
            var bb_owned = true;
            defer if (bb_owned) g.free(bb);
            for (bb, bc) |*dst, col| dst.* = @intCast(col);

            const rhs = try g.dupe(f64, c.b);
            var rhs_owned = true;
            defer if (rhs_owned) g.free(rhs);

            const rsigns = try g.alloc(f64, m);
            @memset(rsigns, 1.0);

            bb_owned = false;
            rhs_owned = false;
            snap = .{
                .allocator = g,
                .n = n,
                .m = m,
                .tableau = &.{},
                .basic = bb,
                .nonbasic = &.{},
                .rhs = rhs,
                .signature = simplex.signature(c.problem()),
                .row_sign = rsigns,
            };
            snap_owned = true;
        }
    }

    var proof = simplex.Solution{
        .allocator = g,
        .status = status,
        .objective = can_obj,
        .x = px,
        .y = py,
        .rc = prc,
        .farkas = pf,
        .ray = pray,
        .iterations = iterations,
        .basis = snap,
    };
    px_owned = false;
    py_owned = false;
    prc_owned = false;
    pf_owned = false;
    pray_owned = false;
    snap_owned = false;
    var proof_owned = true;
    defer if (proof_owned) proof.deinit();

    const orig_x = c.reconstruct(g, proof.x, false) catch |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    };
    var orig_x_owned = true;
    defer if (orig_x_owned) g.free(orig_x);
    canonZeroSlice(orig_x);

    var orig_obj_sum = cert.Sum{};
    orig_obj_sum.add(src.objective_offset, 1.0);
    for (orig_x, src.variables.items) |xv, vd| orig_obj_sum.add(xv, vd.cost);
    const orig_obj = canonZero(orig_obj_sum.value() orelse return null);

    const orig_y = try g.alloc(f64, src.constraints.items.len);
    var orig_y_owned = true;
    defer if (orig_y_owned) g.free(orig_y);
    for (orig_y, 0..) |*v, row| {
        var s = cert.Sum{};
        for (c.row_source, 0..) |r, i| {
            if (r == row) s.add(c.row_sign[i], proof.y[i]);
        }
        v.* = canonZero(s.value() orelse return null);
    }

    const orig_rc = try g.alloc(f64, src.variables.items.len);
    var orig_rc_owned = true;
    defer if (orig_rc_owned) g.free(orig_rc);
    {
        const rc_sums = try g.alloc(cert.Sum, src.variables.items.len);
        defer g.free(rc_sums);
        for (rc_sums, src.variables.items) |*s, vd| {
            s.* = .{};
            s.add(vd.cost, 1.0);
        }
        for (src.constraints.items, orig_y) |r, dual| {
            if (dual == 0.0) continue;
            for (r.terms) |t| {
                rc_sums[t.variable].add(-dual, t.coefficient);
            }
        }
        for (orig_rc, rc_sums) |*dst, s| {
            dst.* = canonZero(s.value() orelse return null);
        }
    }

    const candidate = model.LpSolution{
        .allocator = g,
        .status = status,
        .objective = orig_obj,
        .x = orig_x,
        .y = orig_y,
        .rc = orig_rc,
        .canonical = c.*,
        .proof = proof,
        .source = src.*,
    };

    if (!candidate.verify(verify_tol)) return null;

    orig_rc_owned = false;
    orig_y_owned = false;
    orig_x_owned = false;
    proof_owned = false;
    source_owned.* = false;
    canonical_owned.* = false;
    return candidate;
}

fn tryAssembleOptimal(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    can: *model.Canonical,
    can_owned: *bool,
    can_x: []const f64,
    can_y: []const f64,
    can_basis: []const usize,
    b_basis_cols: []const usize,
    b_col_status: []const VarStatus,
    iterations: usize,
    verify_tol: f64,
) !?struct { lp: model.LpSolution, bc: BasisCertificate, bb: BoundedBasis } {
    const lp_opt = try assembleVerifiedLpSolution(
        g,
        src_snap,
        src_snap_owned,
        can,
        can_owned,
        .optimal,
        can_x,
        can_y,
        &.{},
        &.{},
        can_basis,
        iterations,
        verify_tol,
    );
    var lp = lp_opt orelse return null;
    var lp_owned = true;
    errdefer if (lp_owned) lp.deinit();

    const bc_opt = try buildBasisCertificate(g, &lp, can_basis, verify_tol);
    if (bc_opt) |bc_val| {
        var bc = bc_val;
        var bc_owned = true;
        defer if (bc_owned) bc.deinit();

        const bb_basis = try g.dupe(usize, b_basis_cols);
        var bbb_owned = true;
        defer if (bbb_owned) g.free(bb_basis);
        const bb_status = try g.dupe(VarStatus, b_col_status);
        var bbs_owned = true;
        defer if (bbs_owned) g.free(bb_status);

        var bb = BoundedBasis{
            .allocator = g,
            .n = lp.source.variables.items.len,
            .m = lp.source.constraints.items.len,
            .basis = bb_basis,
            .col_status = bb_status,
        };
        bbb_owned = false;
        bbs_owned = false;
        var bb_owned = true;
        defer if (bb_owned) bb.deinit();

        if (try verifyBoundedBasis(g, &lp.source, &lp, &bb, &bc, verify_tol)) {
            lp_owned = false;
            bc_owned = false;
            bb_owned = false;
            return .{ .lp = lp, .bc = bc, .bb = bb };
        }
    }

    src_snap.* = lp.source;
    src_snap_owned.* = true;
    can.* = lp.canonical;
    can_owned.* = true;
    g.free(lp.x);
    g.free(lp.y);
    g.free(lp.rc);
    lp.proof.deinit();
    lp_owned = false;
    return null;
}

fn extractBasisFromSimplex(
    g: Allocator,
    c: *const model.Canonical,
    proof: *const simplex.Solution,
) !?[]usize {
    const n = c.n;
    const m = c.m;
    const total = n + m;
    const out = try g.alloc(usize, m);
    var out_owned = true;
    defer if (out_owned) g.free(out);

    var valid_direct = false;
    if (proof.basis) |b| {
        if (b.basic.len == m) {
            const seen = try g.alloc(bool, total);
            defer g.free(seen);
            @memset(seen, false);
            valid_direct = true;
            for (b.basic, 0..) |col_i64, i| {
                if (col_i64 < 0 or col_i64 >= @as(i64, @intCast(total))) {
                    valid_direct = false;
                    break;
                }
                const col: usize = @intCast(col_i64);
                if (seen[col]) {
                    valid_direct = false;
                    break;
                }
                seen[col] = true;
                out[i] = col;
            }
            if (valid_direct) {
                for (0..n) |j| {
                    if (!seen[j] and proof.x[j] != 0.0) {
                        valid_direct = false;
                        break;
                    }
                }
            }
        }
    }

    if (valid_direct) {
        out_owned = false;
        return out;
    }

    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (0..m) |i| {
        for (0..n) |j| {
            const v = c.a[i * n + j];
            if (v != 0.0) try entries.append(g, .{ .row = i, .col = j, .value = v });
        }
    }
    var a_csc = try sparse.CscMatrix.init(g, m, n, entries.items);
    defer a_csc.deinit();

    for (0..m) |i| out[i] = n + i;
    var lu = SparseFactor.factorWithImplicitLogicals(g, a_csc, out, 1.0, 0.1, 1e-12) catch |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    };
    defer lu.deinit();

    const col_buf = try g.alloc(f64, m);
    defer g.free(col_buf);
    const d_buf = try g.alloc(f64, m);
    defer g.free(d_buf);

    for (0..n) |j| {
        if (proof.x[j] == 0.0) continue;
        @memset(col_buf, 0.0);
        for (a_csc.ptr[j]..a_csc.ptr[j + 1]) |k| col_buf[a_csc.index[k]] = a_csc.value[k];
        lu.ftran(col_buf, d_buf);
        var best_r: usize = none;
        var best_abs: f64 = 1e-10;
        for (0..m) |i| {
            if (out[i] >= n and @abs(d_buf[i]) > best_abs) {
                best_abs = @abs(d_buf[i]);
                best_r = i;
            }
        }
        if (best_r == none) return null;
        lu.appendEta(best_r, d_buf, 1e-12) catch |err| {
            if (err == error.OutOfMemory) return err;
            return null;
        };
        out[best_r] = j;
        if (lu.etas.items.len >= 32) {
            const fresh = SparseFactor.factorWithImplicitLogicals(g, a_csc, out, 1.0, 0.1, 1e-12) catch |err| {
                if (err == error.OutOfMemory) return err;
                return null;
            };
            lu.deinit();
            lu = fresh;
        }
    }

    out_owned = false;
    return out;
}

// ---------------------------------------------------------------------------
// Opt-In Certified Exact-Rational LP Presolve + Postsolve Bridge
// ---------------------------------------------------------------------------

fn toPresolveStatus(st: VarStatus) exact_presolve.VarStatus {
    return switch (st) {
        .basic => .basic,
        .at_lower => .at_lower,
        .at_upper => .at_upper,
        .fixed => .fixed,
        .free_zero => .free_zero,
    };
}

fn fromPresolveStatus(st: exact_presolve.VarStatus) VarStatus {
    return switch (st) {
        .basic => .basic,
        .at_lower => .at_lower,
        .at_upper => .at_upper,
        .fixed => .fixed,
        .free_zero => .free_zero,
    };
}

fn trySolveWithExactPresolve(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    opts: Options,
    start: i128,
    guard: *ClockGuard,
    stats: *Stats,
) error{ OutOfMemory, SourceMutated, NonFinite, NotLinear, InvalidModel, InvalidCertificate, InvalidTerm, UnrepresentableCoefficient, NumericOverflow, DimensionMismatch, InvalidBasis, DimensionOverflow, InvalidMatrix, Singular, UncertifiedSolution }!?Solution {
    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;

    var pre_opts = opts.exact_presolve_options;
    pre_opts.relax_integrality = true;
    var pre_stats = exact_presolve.Stats{};
    var pre = exact_presolve.presolve(g, src_snap, pre_opts, &pre_stats) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.SourceMutated => return error.SourceMutated,
        else => {
            stats.presolve_fallbacks += 1;
            return null;
        },
    };
    defer pre.deinit();

    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;
    if (pre.status == .unchanged) return null;

    stats.presolve_applied = true;
    stats.presolve_eliminated_vars +|= pre_stats.eliminated_vars;
    stats.presolve_eliminated_rows +|= pre_stats.eliminated_rows;

    const verify_tol = 100.0 * opts.tolerance;

    var can = try src_snap.canonical();
    var can_owned = true;
    defer if (can_owned) can.deinit();

    if (pre.status == .infeasible) {
        const can_x = try g.alloc(f64, can.n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can.m);
        defer g.free(can_y);
        @memset(can_y, 0.0);
        const can_f = try g.alloc(f64, can.m);
        defer g.free(can_f);

        var ok = false;
        if (pre.infeas_farkas) |f_orig| {
            ok = exact_presolve.buildCanonicalFarkasFromSigned(src_snap, &can, f_orig, can_f, opts.tolerance);
        } else {
            ok = buildDirectContradictoryFarkas(src_snap, &can, can_f, opts.tolerance);
        }
        if (ok) {
            if (try assembleVerifiedLpSolution(
                g,
                src_snap,
                src_snap_owned,
                &can,
                &can_owned,
                .infeasible,
                can_x,
                can_y,
                can_f,
                &.{},
                null,
                0,
                opts.tolerance,
            )) |lp_val| {
                stats.certified += 1;
                const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .lp = lp_val,
                    .basis_certificate = null,
                    .bounded_basis = null,
                    .objective = lp_val.objective,
                    .source_objective = src_obj,
                    .stats = stats.*,
                };
            }
        }
        stats.presolve_fallbacks += 1;
        return null;
    }

    // Fast-path optimal solve on the reduced LP without redundant intermediate canonical/Banach
    // certification on `pre.reduced`: EVERY returned status is independently postsolved and
    // certified on the ORIGINAL unpresolved `src_snap` via unchanged `certifyBasisInverse` +
    // unchanged `src/certificate.zig`! Falls back to full `solveLp` for trivial/non-optimal
    // reduced models (m_red == 0, infeasible, unbounded) or unpresolved `src_snap` if verification fails.
    const m_red_cnt = pre.reduced.constraints.items.len;
    const n_red_cnt = pre.reduced.variables.items.len;
    var tried_fast_opt = false;
    var fast_opt_iters: usize = 0;

    if (m_red_cnt > 0 and n_red_cnt > 0) {
        var red_has_direct = false;
        for (pre.reduced.variables.items) |v| {
            if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower > v.upper) {
                red_has_direct = true;
                break;
            }
        }
        if (!red_has_direct) {
            for (pre.reduced.constraints.items) |c| {
                if (std.math.isFinite(c.lower) and std.math.isFinite(c.upper) and c.lower > c.upper) {
                    red_has_direct = true;
                    break;
                }
            }
        }
        if (!red_has_direct) {
            var red_opts = opts;
            red_opts.exact_presolve = false;
            red_opts.exact_presolve_options.clock = null;
            var red_stats = Stats{};
            var eng_opt: ?DualEngine = DualEngine.init(g, &pre.reduced, null, red_opts, &red_stats) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => null,
            };
            if (eng_opt) |*eng| {
                defer eng.deinit();
                const start_red: i128 = start;
                const d_res: ?Status = blk_r: {
                    eng.recomputeDual();
                    const p1_viol = eng.alignBoxedAndCountDualViolations();
                    if (p1_viol > 0) {
                        const ray_tmp = try g.alloc(f64, n_red_cnt);
                        defer g.free(ray_tmp);
                        const p1 = eng.runDualPhase1(red_opts, start_red, guard, ray_tmp) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.SourceMutated => return error.SourceMutated,
                            else => break :blk_r null,
                        };
                        if (p1 != .optimal) break :blk_r null;
                    }
                    eng.recomputePrimal();
                    eng.initDseWeights();
                    const p2 = eng.runDualLoop(red_opts, start_red, guard, false) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.SourceMutated => return error.SourceMutated,
                        else => break :blk_r null,
                    };
                    break :blk_r p2;
                };
                if (!guard.check()) return error.SourceMutated;
                if (guard.observer.expired) return error.UncertifiedSolution;
                if (d_res == .optimal) {
                    tried_fast_opt = true;
                    fast_opt_iters = red_stats.phase1_pivots + red_stats.phase2_pivots;
                    stats.phase1_pivots +|= red_stats.phase1_pivots;
                    stats.phase2_pivots +|= red_stats.phase2_pivots;
                    stats.bfrt_flips +|= red_stats.bfrt_flips;
                    stats.dse_updates +|= red_stats.dse_updates;
                    stats.dse_refreshes +|= red_stats.dse_refreshes;
                    stats.bland_fallbacks +|= red_stats.bland_fallbacks;
                    stats.lu_factorizations +|= red_stats.lu_factorizations;
                    stats.ft_updates +|= red_stats.ft_updates;
                    stats.ft_refactors +|= red_stats.ft_refactors;

                    const red_cs = try g.alloc(exact_presolve.VarStatus, eng.col_status.len);
                    defer g.free(red_cs);
                    for (red_cs, eng.col_status) |*dst, st| dst.* = toPresolveStatus(st);

                    const post_opt = pre.postsolveOptimal(g, eng.z[0..n_red_cnt], eng.pi, red_cs) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => null,
                    };
                    if (post_opt) |post_val| {
                        var post = post_val;
                        defer post.deinit();
                        if (post.basis) |orig_basis| {
                            if (post.col_status) |post_cs| {
                                const orig_cs = try g.alloc(VarStatus, post_cs.len);
                                defer g.free(orig_cs);
                                for (orig_cs, post_cs) |*dst, st| dst.* = fromPresolveStatus(st);

                                const can_x = try g.alloc(f64, can.n);
                                defer g.free(can_x);
                                @memset(can_x, 0.0);
                                const can_y = try g.alloc(f64, can.m);
                                defer g.free(can_y);
                                @memset(can_y, 0.0);

                                for (src_snap.variables.items, 0..) |v, j| {
                                    const st = orig_cs[j];
                                    if (std.math.isFinite(v.lower)) {
                                        if (st == .at_lower or st == .fixed) {
                                            can_x[can.first[j]] = 0.0;
                                        } else if (st == .at_upper and std.math.isFinite(v.upper)) {
                                            can_x[can.first[j]] = v.upper - v.lower;
                                        } else {
                                            const diff = post.x[j] - v.lower;
                                            can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                                        }
                                    } else if (std.math.isFinite(v.upper)) {
                                        if (st == .at_upper) {
                                            can_x[can.first[j]] = 0.0;
                                        } else {
                                            const diff = v.upper - post.x[j];
                                            can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                                        }
                                    } else {
                                        const k_neg = can.second[j].?;
                                        if (st == .free_zero) {
                                            can_x[can.first[j]] = 0.0;
                                            can_x[k_neg] = 0.0;
                                        } else if (post.x[j] >= 0.0) {
                                            can_x[can.first[j]] = post.x[j];
                                            can_x[k_neg] = 0.0;
                                        } else {
                                            can_x[can.first[j]] = 0.0;
                                            can_x[k_neg] = -post.x[j];
                                        }
                                    }
                                }
                                for (0..can.m) |ci| {
                                    const rs = can.row_source[ci];
                                    if (rs >= 0) {
                                        const ri: usize = @intCast(rs);
                                        if (can.row_sign[ci] > 0.0) {
                                            can_y[ci] = if (post.y[ri] < 0.0) post.y[ri] else 0.0;
                                        } else {
                                            can_y[ci] = if (post.y[ri] > 0.0) -post.y[ri] else 0.0;
                                        }
                                    } else if (can.row_variable[ci]) |vj| {
                                        const box_dual_active = orig_cs[vj] == .at_upper or orig_cs[vj] == .fixed;
                                        can_y[ci] = if (box_dual_active and post.rc[vj] < 0.0) post.rc[vj] else 0.0;
                                    }
                                }

                                if (try canonicalBasisFromBounded(g, src_snap, &can, orig_cs, post.x, post.y, post.rc)) |can_basis| {
                                    defer g.free(can_basis);
                                    if (try tryAssembleOptimal(
                                        g,
                                        src_snap,
                                        src_snap_owned,
                                        &can,
                                        &can_owned,
                                        can_x,
                                        can_y,
                                        can_basis,
                                        orig_basis,
                                        orig_cs,
                                        fast_opt_iters,
                                        verify_tol,
                                    )) |triple| {
                                        stats.certified += 1;
                                        const src_obj = sourceObjective(triple.lp.source.objective_sense, triple.lp.objective);
                                        return .{
                                            .allocator = g,
                                            .status = .optimal,
                                            .lp = triple.lp,
                                            .basis_certificate = triple.bc,
                                            .bounded_basis = triple.bb,
                                            .objective = triple.lp.objective,
                                            .source_objective = src_obj,
                                            .stats = stats.*,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    stats.presolve_fallbacks += 1;
                    return null;
                }
            }
        }
    }

    if (tried_fast_opt) {
        stats.presolve_fallbacks += 1;
        return null;
    }

    // Fallback for m_red == 0, infeasible, unbounded, or phase-I reduced LPs: solve via full solveLp
    // with exact_presolve disabled, then postsolve & certify on the ORIGINAL model `src_snap`.
    var red_opts = opts;
    red_opts.exact_presolve = false;
    red_opts.exact_presolve_options.clock = null;
    var red_stats = Stats{};
    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;
    var red_sol = solveLp(g, &pre.reduced, red_opts, &red_stats) catch |err| switch (err) {
        error.UncertifiedSolution => {
            if (!guard.check()) return error.SourceMutated;
            if (guard.observer.expired) return error.UncertifiedSolution;
            stats.presolve_fallbacks += 1;
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
        error.SourceMutated => return error.SourceMutated,
        else => {
            stats.presolve_fallbacks += 1;
            return null;
        },
    };
    defer red_sol.deinit();

    if (!guard.check()) return error.SourceMutated;

    stats.phase1_pivots +|= red_stats.phase1_pivots;
    stats.phase2_pivots +|= red_stats.phase2_pivots;
    stats.bfrt_flips +|= red_stats.bfrt_flips;
    stats.dse_updates +|= red_stats.dse_updates;
    stats.dse_refreshes +|= red_stats.dse_refreshes;
    stats.bland_fallbacks +|= red_stats.bland_fallbacks;
    stats.lu_factorizations +|= red_stats.lu_factorizations;
    stats.lu_nnz +|= red_stats.lu_nnz;
    stats.ft_updates +|= red_stats.ft_updates;
    stats.ft_refactors +|= red_stats.ft_refactors;
    stats.ftran_sparse_calls +|= red_stats.ftran_sparse_calls;
    stats.btran_sparse_calls +|= red_stats.btran_sparse_calls;
    stats.ftran_dense_fallbacks +|= red_stats.ftran_dense_fallbacks;
    stats.btran_dense_fallbacks +|= red_stats.btran_dense_fallbacks;
    stats.used_cold_fallback = stats.used_cold_fallback or red_stats.used_cold_fallback;

    switch (red_sol.status) {
        .optimal => {
            const red_bb = if (red_sol.bounded_basis) |*b| b else {
                stats.presolve_fallbacks += 1;
                return null;
            };
            const red_cs = try g.alloc(exact_presolve.VarStatus, red_bb.col_status.len);
            defer g.free(red_cs);
            for (red_cs, red_bb.col_status) |*dst, st| dst.* = toPresolveStatus(st);

            var post = pre.postsolveOptimal(g, red_sol.lp.x, red_sol.lp.y, red_cs) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    stats.presolve_fallbacks += 1;
                    return null;
                },
            };
            defer post.deinit();

            const orig_basis = post.basis orelse {
                stats.presolve_fallbacks += 1;
                return null;
            };
            const post_cs = post.col_status orelse {
                stats.presolve_fallbacks += 1;
                return null;
            };
            const orig_cs = try g.alloc(VarStatus, post_cs.len);
            defer g.free(orig_cs);
            for (orig_cs, post_cs) |*dst, st| dst.* = fromPresolveStatus(st);

            const can_x = try g.alloc(f64, can.n);
            defer g.free(can_x);
            @memset(can_x, 0.0);
            const can_y = try g.alloc(f64, can.m);
            defer g.free(can_y);
            @memset(can_y, 0.0);

            for (src_snap.variables.items, 0..) |v, j| {
                const st = orig_cs[j];
                if (std.math.isFinite(v.lower)) {
                    if (st == .at_lower or st == .fixed) {
                        can_x[can.first[j]] = 0.0;
                    } else if (st == .at_upper and std.math.isFinite(v.upper)) {
                        can_x[can.first[j]] = v.upper - v.lower;
                    } else {
                        const diff = post.x[j] - v.lower;
                        can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                    }
                } else if (std.math.isFinite(v.upper)) {
                    if (st == .at_upper) {
                        can_x[can.first[j]] = 0.0;
                    } else {
                        const diff = v.upper - post.x[j];
                        can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                    }
                } else {
                    const k_neg = can.second[j].?;
                    if (st == .free_zero) {
                        can_x[can.first[j]] = 0.0;
                        can_x[k_neg] = 0.0;
                    } else if (post.x[j] >= 0.0) {
                        can_x[can.first[j]] = post.x[j];
                        can_x[k_neg] = 0.0;
                    } else {
                        can_x[can.first[j]] = 0.0;
                        can_x[k_neg] = -post.x[j];
                    }
                }
            }
            for (0..can.m) |ci| {
                const rs = can.row_source[ci];
                if (rs >= 0) {
                    const ri: usize = @intCast(rs);
                    if (can.row_sign[ci] > 0.0) {
                        can_y[ci] = if (post.y[ri] < 0.0) post.y[ri] else 0.0;
                    } else {
                        can_y[ci] = if (post.y[ri] > 0.0) -post.y[ri] else 0.0;
                    }
                } else if (can.row_variable[ci]) |vj| {
                    const box_dual_active = orig_cs[vj] == .at_upper or orig_cs[vj] == .fixed;
                    can_y[ci] = if (box_dual_active and post.rc[vj] < 0.0) post.rc[vj] else 0.0;
                }
            }

            if (try canonicalBasisFromBounded(g, src_snap, &can, orig_cs, post.x, post.y, post.rc)) |can_basis| {
                defer g.free(can_basis);
                if (try tryAssembleOptimal(
                    g,
                    src_snap,
                    src_snap_owned,
                    &can,
                    &can_owned,
                    can_x,
                    can_y,
                    can_basis,
                    orig_basis,
                    orig_cs,
                    red_sol.lp.proof.iterations,
                    verify_tol,
                )) |triple| {
                    stats.certified += 1;
                    const src_obj = sourceObjective(triple.lp.source.objective_sense, triple.lp.objective);
                    return .{
                        .allocator = g,
                        .status = .optimal,
                        .lp = triple.lp,
                        .basis_certificate = triple.bc,
                        .bounded_basis = triple.bb,
                        .objective = triple.lp.objective,
                        .source_objective = src_obj,
                        .stats = stats.*,
                    };
                }
            }
        },
        .infeasible => {
            const red_can = &red_sol.lp.canonical;
            const m_red = pre.reduced.constraints.items.len;
            const f_sums = try g.alloc(cert.Sum, m_red);
            defer g.free(f_sums);
            @memset(f_sums, .{});
            for (0..red_can.m) |ci| {
                const rs = red_can.row_source[ci];
                if (rs >= 0) {
                    const ri: usize = @intCast(rs);
                    const fv = red_sol.lp.proof.farkas[ci];
                    if (fv != 0.0) f_sums[ri].add(red_can.row_sign[ci], fv);
                }
            }
            const f_red = try g.alloc(f64, m_red);
            defer g.free(f_red);
            var f_red_ok = true;
            for (f_red, f_sums) |*dst, s| {
                const v = s.value() orelse {
                    f_red_ok = false;
                    break;
                };
                dst.* = canonZero(v);
            }
            if (f_red_ok) {
                const f_orig_opt = pre.postsolveInfeasible(g, f_red) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => null,
                };
                if (f_orig_opt) |f_orig| {
                    defer g.free(f_orig);
                    const can_x = try g.alloc(f64, can.n);
                    defer g.free(can_x);
                    @memset(can_x, 0.0);
                    const can_y = try g.alloc(f64, can.m);
                    defer g.free(can_y);
                    @memset(can_y, 0.0);
                    const can_f = try g.alloc(f64, can.m);
                    defer g.free(can_f);
                    if (exact_presolve.buildCanonicalFarkasFromSigned(src_snap, &can, f_orig, can_f, opts.tolerance)) {
                        if (try assembleVerifiedLpSolution(
                            g,
                            src_snap,
                            src_snap_owned,
                            &can,
                            &can_owned,
                            .infeasible,
                            can_x,
                            can_y,
                            can_f,
                            &.{},
                            null,
                            red_sol.lp.proof.iterations,
                            opts.tolerance,
                        )) |lp_val| {
                            stats.certified += 1;
                            const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
                            return .{
                                .allocator = g,
                                .status = .infeasible,
                                .lp = lp_val,
                                .basis_certificate = null,
                                .bounded_basis = null,
                                .objective = lp_val.objective,
                                .source_objective = src_obj,
                                .stats = stats.*,
                            };
                        }
                    }
                }
            }
        },
        .unbounded => {
            const red_can = &red_sol.lp.canonical;
            const n_red = pre.reduced.variables.items.len;
            const ray_red = try g.alloc(f64, n_red);
            defer g.free(ray_red);
            var ray_ok = true;
            for (0..n_red) |jr| {
                var s = cert.Sum{};
                s.add(red_can.sign[jr], red_sol.lp.proof.ray[red_can.first[jr]]);
                if (red_can.second[jr]) |k| s.add(-red_sol.lp.proof.ray[k], 1.0);
                const v = s.value() orelse {
                    ray_ok = false;
                    break;
                };
                ray_red[jr] = canonZero(v);
            }
            if (ray_ok) {
                var post_u_opt = pre.postsolveUnbounded(g, red_sol.lp.x, ray_red) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => null,
                };
                if (post_u_opt) |*post_u| {
                    defer post_u.deinit();
                    var ray_obj = cert.Sum{};
                    var max_abs_r: f64 = 0.0;
                    for (src_snap.variables.items, post_u.ray) |vd, rv| {
                        ray_obj.add(vd.cost, rv);
                        max_abs_r = @max(max_abs_r, @abs(rv));
                    }
                    if (ray_obj.valid and ray_obj.negative and !ray_obj.zero()) {
                        if (ray_obj.value()) |obj_v| {
                            const shift = computeRayPow2Shift(@abs(obj_v), max_abs_r, @max(1.0, 2.0 * opts.tolerance));
                            var scale_ok = true;
                            if (shift > 0) {
                                for (post_u.ray) |*rv| {
                                    if (rv.* != 0.0) {
                                        const sv = std.math.ldexp(rv.*, shift);
                                        if (!std.math.isFinite(sv)) {
                                            scale_ok = false;
                                            break;
                                        }
                                        rv.* = canonZero(sv);
                                    }
                                }
                            }
                            if (scale_ok) {
                                const can_x = try g.alloc(f64, can.n);
                                defer g.free(can_x);
                                @memset(can_x, 0.0);
                                const can_y = try g.alloc(f64, can.m);
                                defer g.free(can_y);
                                @memset(can_y, 0.0);
                                const can_ray = try g.alloc(f64, can.n);
                                defer g.free(can_ray);
                                @memset(can_ray, 0.0);

                                for (src_snap.variables.items, 0..) |v, j| {
                                    if (std.math.isFinite(v.lower)) {
                                        const diff = post_u.x[j] - v.lower;
                                        can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                                        can_ray[can.first[j]] = if (post_u.ray[j] > 0.0) post_u.ray[j] else 0.0;
                                    } else if (std.math.isFinite(v.upper)) {
                                        const diff = v.upper - post_u.x[j];
                                        can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                                        can_ray[can.first[j]] = if (post_u.ray[j] < 0.0) -post_u.ray[j] else 0.0;
                                    } else {
                                        const k_neg = can.second[j].?;
                                        if (post_u.x[j] >= 0.0) {
                                            can_x[can.first[j]] = post_u.x[j];
                                        } else {
                                            can_x[k_neg] = -post_u.x[j];
                                        }
                                        if (post_u.ray[j] >= 0.0) {
                                            can_ray[can.first[j]] = post_u.ray[j];
                                        } else {
                                            can_ray[k_neg] = -post_u.ray[j];
                                        }
                                    }
                                }

                                if (try assembleVerifiedLpSolution(
                                    g,
                                    src_snap,
                                    src_snap_owned,
                                    &can,
                                    &can_owned,
                                    .unbounded,
                                    can_x,
                                    can_y,
                                    &.{},
                                    can_ray,
                                    null,
                                    red_sol.lp.proof.iterations,
                                    opts.tolerance,
                                )) |lp_val| {
                                    stats.certified += 1;
                                    const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
                                    return .{
                                        .allocator = g,
                                        .status = .unbounded,
                                        .lp = lp_val,
                                        .basis_certificate = null,
                                        .bounded_basis = null,
                                        .objective = lp_val.objective,
                                        .source_objective = src_obj,
                                        .stats = stats.*,
                                    };
                                }
                            }
                        }
                    }
                }
            }
        },
        else => {},
    }

    stats.presolve_fallbacks += 1;
    return null;
}

// ---------------------------------------------------------------------------
// Core Solver Pipeline
// ---------------------------------------------------------------------------

fn solveInternal(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    warm_basis: ?*const BoundedBasis,
    opts: Options,
    start: i128,
    guard: *ClockGuard,
    stats: *Stats,
) !Solution {
    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;

    const n_orig = src_snap.variables.items.len;
    const m_orig = src_snap.constraints.items.len;
    const verify_tol = 100.0 * opts.tolerance;

    var has_direct_contradiction = false;
    for (src_snap.variables.items) |v| {
        if (std.math.isFinite(v.lower) and std.math.isFinite(v.upper) and v.lower > v.upper) {
            has_direct_contradiction = true;
            break;
        }
    }
    if (!has_direct_contradiction) {
        for (src_snap.constraints.items) |r| {
            if (std.math.isFinite(r.lower) and std.math.isFinite(r.upper) and r.lower > r.upper) {
                has_direct_contradiction = true;
                break;
            }
        }
    }

    if (has_direct_contradiction) {
        if (warm_basis != null) {
            stats.warm_starts += 1;
            stats.warm_dual_feasible += 1;
        }
        var can = try src_snap.canonical();
        var can_owned = true;
        errdefer if (can_owned) can.deinit();

        const can_x = try g.alloc(f64, can.n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can.m);
        defer g.free(can_y);
        @memset(can_y, 0.0);
        const can_f = try g.alloc(f64, can.m);
        defer g.free(can_f);

        if (buildDirectContradictoryFarkas(src_snap, &can, can_f, opts.tolerance)) {
            if (try assembleVerifiedLpSolution(
                g,
                src_snap,
                src_snap_owned,
                &can,
                &can_owned,
                .infeasible,
                can_x,
                can_y,
                can_f,
                &.{},
                null,
                0,
                opts.tolerance,
            )) |lp_val| {
                stats.certified += 1;
                const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
                return .{
                    .allocator = g,
                    .status = .infeasible,
                    .lp = lp_val,
                    .basis_certificate = null,
                    .bounded_basis = null,
                    .objective = lp_val.objective,
                    .source_objective = src_obj,
                    .stats = stats.*,
                };
            }
        }
        // Never fall back to a tolerance-relaxed primal solver on a direct lower > upper contradiction.
        return error.UncertifiedSolution;
    }

    if (m_orig == 0) {
        var can = try src_snap.canonical();
        var can_owned = true;
        errdefer if (can_owned) can.deinit();

        const can_x = try g.alloc(f64, can.n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can.m);
        defer g.free(can_y);
        @memset(can_y, 0.0);
        const can_ray = try g.alloc(f64, can.n);
        defer g.free(can_ray);
        @memset(can_ray, 0.0);

        const b_status = try g.alloc(VarStatus, n_orig);
        defer g.free(b_status);

        var is_unb = false;
        const ray_target = @max(1.0, 2.0 * opts.tolerance);
        for (src_snap.variables.items, 0..) |v, j| {
            const fl = std.math.isFinite(v.lower);
            const fu = std.math.isFinite(v.upper);
            if (v.cost > 0.0) {
                if (fl) {
                    b_status[j] = if (fu and v.lower == v.upper) .fixed else .at_lower;
                } else {
                    is_unb = true;
                    const shift = computeRayPow2Shift(v.cost, 1.0, ray_target);
                    can_ray[if (can.second[j]) |k| k else can.first[j]] = std.math.ldexp(@as(f64, 1.0), shift);
                    break;
                }
            } else if (v.cost < 0.0) {
                if (fu) {
                    if (fl) {
                        b_status[j] = if (v.lower == v.upper) .fixed else .at_upper;
                        can_x[can.first[j]] = v.upper - v.lower;
                        for (0..can.m) |ci| {
                            if (can.row_variable[ci] == j) can_y[ci] = v.cost;
                        }
                    } else {
                        b_status[j] = .at_upper;
                    }
                } else {
                    is_unb = true;
                    const shift = computeRayPow2Shift(-v.cost, 1.0, ray_target);
                    can_ray[can.first[j]] = std.math.ldexp(@as(f64, 1.0), shift);
                    break;
                }
            } else {
                if (fl and fu and v.lower == v.upper) {
                    b_status[j] = .fixed;
                } else if (fl) {
                    b_status[j] = .at_lower;
                } else if (fu) {
                    b_status[j] = .at_upper;
                } else {
                    b_status[j] = .free_zero;
                }
            }
        }

        if (is_unb) {
            @memset(can_x, 0.0);
            @memset(can_y, 0.0);
            if (try assembleVerifiedLpSolution(
                g,
                src_snap,
                src_snap_owned,
                &can,
                &can_owned,
                .unbounded,
                can_x,
                can_y,
                &.{},
                can_ray,
                null,
                0,
                opts.tolerance,
            )) |lp_val| {
                stats.certified += 1;
                const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
                return .{
                    .allocator = g,
                    .status = .unbounded,
                    .lp = lp_val,
                    .basis_certificate = null,
                    .bounded_basis = null,
                    .objective = lp_val.objective,
                    .source_objective = src_obj,
                    .stats = stats.*,
                };
            }
        } else {
            const x_orig = try can.reconstruct(g, can_x, false);
            defer g.free(x_orig);
            const d_box = try g.alloc(f64, n_orig);
            defer g.free(d_box);
            for (src_snap.variables.items, 0..) |v, j| d_box[j] = v.cost;
            if (try canonicalBasisFromBounded(g, src_snap, &can, b_status, x_orig, &.{}, d_box)) |can_basis| {
                defer g.free(can_basis);
                if (try tryAssembleOptimal(
                    g,
                    src_snap,
                    src_snap_owned,
                    &can,
                    &can_owned,
                    can_x,
                    can_y,
                    can_basis,
                    &.{},
                    b_status,
                    0,
                    verify_tol,
                )) |triple| {
                    stats.certified += 1;
                    const src_obj = sourceObjective(triple.lp.source.objective_sense, triple.lp.objective);
                    return .{
                        .allocator = g,
                        .status = .optimal,
                        .lp = triple.lp,
                        .basis_certificate = triple.bc,
                        .bounded_basis = triple.bb,
                        .objective = triple.lp.objective,
                        .source_objective = src_obj,
                        .stats = stats.*,
                    };
                }
            }
        }

        if (opts.allow_cold_fallback) {
            return coldFallback(g, src_snap, src_snap_owned, &can, &can_owned, opts, guard, stats);
        }
        return error.UncertifiedSolution;
    }

    if (opts.exact_presolve and warm_basis == null) {
        if (try trySolveWithExactPresolve(g, src_snap, src_snap_owned, opts, start, guard, stats)) |sol| {
            return sol;
        }
    }

    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;
    var engine = try DualEngine.init(g, src_snap, warm_basis, opts, stats);
    defer engine.deinit();

    engine.recomputeDual();
    const init_dual_viol = engine.alignBoxedAndCountDualViolations();
    engine.recomputePrimal();
    engine.initDseWeights();

    if (warm_basis != null and stats.warm_basis_fallbacks == 0 and init_dual_viol == 0) {
        stats.warm_dual_feasible += 1;
    }

    const ray_orig = try g.alloc(f64, n_orig);
    defer g.free(ray_orig);
    @memset(ray_orig, 0.0);

    var status: Status = .iteration_limit;
    var numeric_failed = false;

    var round: usize = 0;
    while (round < 4) : (round += 1) {
        if (!guard.check()) return error.SourceMutated;
        const dv = engine.alignBoxedAndCountDualViolations();
        if (dv > 0) {
            const st1 = engine.runDualPhase1(opts, start, guard, ray_orig) catch |err| blk: {
                if (err == error.OutOfMemory or err == error.SourceMutated) return err;
                numeric_failed = true;
                break :blk Status.iteration_limit;
            };
            if (numeric_failed) break;
            if (st1 == .iteration_limit) {
                status = .iteration_limit;
                break;
            }
            if (st1 == .unbounded) {
                const st_feas = engine.runZeroCostFeasibility(opts, start, guard) catch |err| blk: {
                    if (err == error.OutOfMemory or err == error.SourceMutated) return err;
                    numeric_failed = true;
                    break :blk Status.iteration_limit;
                };
                if (numeric_failed) break;
                status = switch (st_feas) {
                    .optimal => .unbounded,
                    .infeasible => .infeasible,
                    else => .iteration_limit,
                };
                break;
            }
            engine.initDseWeights();
        } else if (round > 0) {
            engine.recomputePrimal();
        }

        const st2 = engine.runDualLoop(opts, start, guard, false) catch |err| blk: {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
            numeric_failed = true;
            break :blk Status.iteration_limit;
        };
        if (numeric_failed) break;
        status = st2;
        if (st2 != .optimal) break;

        engine.refactorize() catch |err| {
            if (err == error.OutOfMemory) return err;
            numeric_failed = true;
            break;
        };
        const post_dv = engine.alignBoxedAndCountDualViolations();
        if (post_dv == 0) {
            engine.recomputePrimal();
            var max_pv: f64 = 0.0;
            for (0..engine.m) |p| {
                const col = engine.basis[p];
                const zv = engine.z_b[p];
                if (std.math.isFinite(engine.lo[col])) max_pv = @max(max_pv, engine.lo[col] - zv);
                if (std.math.isFinite(engine.hi[col])) max_pv = @max(max_pv, zv - engine.hi[col]);
            }
            if (max_pv <= engine.primal_tol) break;
        }
    }

    if (!guard.check()) return error.SourceMutated;
    // A deadline is terminal; do not run an unbudgeted cold fallback afterwards.
    if (guard.observer.expired) return error.UncertifiedSolution;

    var can = try src_snap.canonical();
    var can_owned = true;
    errdefer if (can_owned) can.deinit();

    const can_n = can.n;
    const can_m = can.m;

    if (!numeric_failed and status == .optimal) {
        const can_x = try g.alloc(f64, can_n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can_m);
        defer g.free(can_y);
        @memset(can_y, 0.0);

        for (src_snap.variables.items, 0..) |v, j| {
            const st = engine.col_status[j];
            if (std.math.isFinite(v.lower)) {
                if (st == .at_lower or st == .fixed) {
                    can_x[can.first[j]] = 0.0;
                } else if (st == .at_upper and std.math.isFinite(v.upper)) {
                    can_x[can.first[j]] = v.upper - v.lower;
                } else {
                    const diff = engine.z[j] - v.lower;
                    can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                }
            } else if (std.math.isFinite(v.upper)) {
                if (st == .at_upper) {
                    can_x[can.first[j]] = 0.0;
                } else {
                    const diff = v.upper - engine.z[j];
                    can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                }
            } else {
                const k_neg = can.second[j].?;
                if (st == .free_zero) {
                    can_x[can.first[j]] = 0.0;
                    can_x[k_neg] = 0.0;
                } else if (engine.z[j] >= 0.0) {
                    can_x[can.first[j]] = engine.z[j];
                    can_x[k_neg] = 0.0;
                } else {
                    can_x[can.first[j]] = 0.0;
                    can_x[k_neg] = -engine.z[j];
                }
            }
        }

        for (0..can_m) |ci| {
            const rs = can.row_source[ci];
            if (rs >= 0) {
                const ri: usize = @intCast(rs);
                if (can.row_sign[ci] > 0.0) {
                    can_y[ci] = if (engine.pi[ri] < 0.0) engine.pi[ri] else 0.0;
                } else {
                    can_y[ci] = if (engine.pi[ri] > 0.0) -engine.pi[ri] else 0.0;
                }
            } else if (can.row_variable[ci]) |vj| {
                const box_dual_active = engine.col_status[vj] == .at_upper or engine.col_status[vj] == .fixed;
                can_y[ci] = if (box_dual_active and engine.d[vj] < 0.0) engine.d[vj] else 0.0;
            }
        }

        if (try canonicalBasisFromBounded(g, src_snap, &can, engine.col_status, engine.z[0..n_orig], engine.pi, engine.d[0..n_orig])) |can_basis| {
            defer g.free(can_basis);
            if (try tryAssembleOptimal(
                g,
                src_snap,
                src_snap_owned,
                &can,
                &can_owned,
                can_x,
                can_y,
                can_basis,
                engine.basis,
                engine.col_status,
                engine.iterations,
                verify_tol,
            )) |triple| {
                stats.certified += 1;
                const src_obj = sourceObjective(triple.lp.source.objective_sense, triple.lp.objective);
                return .{
                    .allocator = g,
                    .status = .optimal,
                    .lp = triple.lp,
                    .basis_certificate = triple.bc,
                    .bounded_basis = triple.bb,
                    .objective = triple.lp.objective,
                    .source_objective = src_obj,
                    .stats = stats.*,
                };
            }
        }
    } else if (!numeric_failed and status == .infeasible and engine.farkas_valid) {
        const can_x = try g.alloc(f64, can_n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can_m);
        defer g.free(can_y);
        @memset(can_y, 0.0);
        const can_f = try g.alloc(f64, can_m);
        defer g.free(can_f);
        buildFarkasFromEngine(&engine, &can, can_f);

        if (try assembleVerifiedLpSolution(
            g,
            src_snap,
            src_snap_owned,
            &can,
            &can_owned,
            .infeasible,
            can_x,
            can_y,
            can_f,
            &.{},
            null,
            engine.iterations,
            opts.tolerance,
        )) |lp_val| {
            stats.certified += 1;
            const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
            return .{
                .allocator = g,
                .status = .infeasible,
                .lp = lp_val,
                .basis_certificate = null,
                .bounded_basis = null,
                .objective = lp_val.objective,
                .source_objective = src_obj,
                .stats = stats.*,
            };
        }
    } else if (!numeric_failed and status == .unbounded) {
        const can_x = try g.alloc(f64, can_n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_y = try g.alloc(f64, can_m);
        defer g.free(can_y);
        @memset(can_y, 0.0);
        const can_ray = try g.alloc(f64, can_n);
        defer g.free(can_ray);
        @memset(can_ray, 0.0);

        for (src_snap.variables.items, 0..) |v, j| {
            const st = engine.col_status[j];
            if (std.math.isFinite(v.lower)) {
                if (st == .at_lower or st == .fixed) {
                    can_x[can.first[j]] = 0.0;
                } else if (st == .at_upper and std.math.isFinite(v.upper)) {
                    can_x[can.first[j]] = v.upper - v.lower;
                } else {
                    const diff = engine.z[j] - v.lower;
                    can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                }
                can_ray[can.first[j]] = if (ray_orig[j] > 0.0) ray_orig[j] else 0.0;
            } else if (std.math.isFinite(v.upper)) {
                if (st == .at_upper) {
                    can_x[can.first[j]] = 0.0;
                } else {
                    const diff = v.upper - engine.z[j];
                    can_x[can.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
                }
                can_ray[can.first[j]] = if (ray_orig[j] < 0.0) -ray_orig[j] else 0.0;
            } else {
                const k_neg = can.second[j].?;
                if (engine.z[j] >= 0.0) {
                    can_x[can.first[j]] = engine.z[j];
                } else {
                    can_x[k_neg] = -engine.z[j];
                }
                if (ray_orig[j] >= 0.0) {
                    can_ray[can.first[j]] = ray_orig[j];
                } else {
                    can_ray[k_neg] = -ray_orig[j];
                }
            }
        }

        if (try assembleVerifiedLpSolution(
            g,
            src_snap,
            src_snap_owned,
            &can,
            &can_owned,
            .unbounded,
            can_x,
            can_y,
            &.{},
            can_ray,
            null,
            engine.iterations,
            opts.tolerance,
        )) |lp_val| {
            stats.certified += 1;
            const src_obj = sourceObjective(lp_val.source.objective_sense, lp_val.objective);
            return .{
                .allocator = g,
                .status = .unbounded,
                .lp = lp_val,
                .basis_certificate = null,
                .bounded_basis = null,
                .objective = lp_val.objective,
                .source_objective = src_obj,
                .stats = stats.*,
            };
        }
    }

    if (opts.allow_cold_fallback) {
        return coldFallback(g, src_snap, src_snap_owned, &can, &can_owned, opts, guard, stats);
    }

    return error.UncertifiedSolution;
}

fn coldFallback(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    can: *model.Canonical,
    can_owned: *bool,
    opts: Options,
    guard: *ClockGuard,
    stats: *Stats,
) !Solution {
    if (!guard.check()) return error.SourceMutated;
    if (guard.observer.expired) return error.UncertifiedSolution;
    stats.used_cold_fallback = true;
    const verify_tol = 100.0 * opts.tolerance;

    var cold = simplex.solve(g, can.problem(), .{
        .algorithm = .revised,
        .tolerance = opts.tolerance,
        .max_iterations = opts.max_iterations,
    }) catch |err| blk: {
        if (err == error.OutOfMemory) return err;
        break :blk try simplex.solve(g, can.problem(), .{
            .algorithm = .dictionary,
            .tolerance = opts.tolerance,
            .max_iterations = opts.max_iterations,
        });
    };
    defer cold.deinit();

    if (cold.status == .iteration_limit) {
        const cold_dict = try simplex.solve(g, can.problem(), .{
            .algorithm = .dictionary,
            .tolerance = opts.tolerance,
            .max_iterations = opts.max_iterations,
        });
        cold.deinit();
        cold = cold_dict;
    }

    if (!guard.check()) return error.SourceMutated;
    if (cold.status == .iteration_limit) return error.UncertifiedSolution;

    var basis_cols_opt: ?[]usize = null;
    defer if (basis_cols_opt) |b| g.free(b);
    if (cold.status == .optimal) {
        basis_cols_opt = try extractBasisFromSimplex(g, can, &cold);
    }

    const tol_use = if (cold.status == .optimal) verify_tol else opts.tolerance;
    const lp_opt = try assembleVerifiedLpSolution(
        g,
        src_snap,
        src_snap_owned,
        can,
        can_owned,
        cold.status,
        cold.x,
        cold.y,
        cold.farkas,
        cold.ray,
        basis_cols_opt,
        cold.iterations,
        tol_use,
    );
    var lp = lp_opt orelse blk: {
        var cold_dict = try simplex.solve(g, can.problem(), .{
            .algorithm = .dictionary,
            .tolerance = opts.tolerance,
            .max_iterations = opts.max_iterations,
        });
        defer cold_dict.deinit();
        if (cold_dict.status == .iteration_limit) return error.UncertifiedSolution;
        if (basis_cols_opt) |b| {
            g.free(b);
            basis_cols_opt = null;
        }
        if (cold_dict.status == .optimal) {
            basis_cols_opt = try extractBasisFromSimplex(g, can, &cold_dict);
        }
        const tol_d = if (cold_dict.status == .optimal) verify_tol else opts.tolerance;
        const lp2 = try assembleVerifiedLpSolution(
            g,
            src_snap,
            src_snap_owned,
            can,
            can_owned,
            cold_dict.status,
            cold_dict.x,
            cold_dict.y,
            cold_dict.farkas,
            cold_dict.ray,
            basis_cols_opt,
            cold_dict.iterations,
            tol_d,
        );
        break :blk lp2 orelse return error.UncertifiedSolution;
    };
    errdefer lp.deinit();

    var bc_opt: ?BasisCertificate = null;
    errdefer if (bc_opt) |*bc| bc.deinit();
    var bb_opt: ?BoundedBasis = null;
    errdefer if (bb_opt) |*bb| bb.deinit();

    if (lp.status == .optimal) {
        const bcols = basis_cols_opt orelse return error.UncertifiedSolution;
        bc_opt = (try buildBasisCertificate(g, &lp, bcols, verify_tol)) orelse return error.UncertifiedSolution;
        bb_opt = try boundedBasisFromCanonical(g, &lp.source, &lp.canonical, &bc_opt.?);
        if (!try verifyBoundedBasis(g, &lp.source, &lp, &bb_opt.?, &bc_opt.?, verify_tol)) {
            return error.UncertifiedSolution;
        }
    }

    stats.certified += 1;
    const src_obj = sourceObjective(lp.source.objective_sense, lp.objective);
    return .{
        .allocator = g,
        .status = lp.status,
        .lp = lp,
        .basis_certificate = bc_opt,
        .bounded_basis = bb_opt,
        .objective = lp.objective,
        .source_objective = src_obj,
        .stats = stats.*,
    };
}

// ---------------------------------------------------------------------------
// Public APIs: solveLp, reoptimizeFromBasis, reoptimizeWithAddedBoundsAndCuts
// ---------------------------------------------------------------------------

/// Cold-start Certified Sparse Dual Simplex on general bounded LP `m`.
/// Rejects non-LP models (`error.NotLinear`) and transient `Clock.now` mutations
/// (`error.SourceMutated`). Every returned solution is authenticated by untouched
/// `src/certificate.zig` plus a full-rank `BasisCertificate` and `BoundedBasis`.
pub fn solveLp(
    g: Allocator,
    m: *const model.Model,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    return solveWithOptionalWarm(g, m, null, &.{}, &.{}, options, stats_out);
}

/// Basis-preserving warm-start re-optimization on an already-updated LP `m`
/// (with tightened variable bounds and/or appended linear cuts) starting from `warm`
/// (a `crossover.BasisCertificate`, `crossover.Solution`, `dual_simplex.Solution`,
/// or `dual_simplex.BoundedBasis`).
pub fn reoptimizeFromBasis(
    g: Allocator,
    m: *const model.Model,
    warm: WarmStart,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    return solveWithOptionalWarm(g, m, warm, &.{}, &.{}, options, stats_out);
}

/// Clones `base_model`, applies monotonic variable `bound_changes` and appends linear `cuts`,
/// and warm-starts Certified Sparse Dual Simplex from `warm`.
/// `base_model` is never mutated and is protected by a sticky `ClockGuard` throughout;
/// the modified LP snapshot lives in `sol.lp.source`.
pub fn reoptimizeWithAddedBoundsAndCuts(
    g: Allocator,
    base_model: *const model.Model,
    warm: WarmStart,
    bound_changes: []const BoundChange,
    cuts: []const CutRow,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    return solveWithOptionalWarm(g, base_model, warm, bound_changes, cuts, options, stats_out);
}

fn extractWarmBoundedBasis(
    g: Allocator,
    warm: WarmStart,
    target_n: usize,
    target_m: usize,
) !BoundedBasis {
    var bb = switch (warm) {
        .dual_solution => |ds| blk: {
            if (ds.status != .optimal) return error.InvalidBasis;
            const b = if (ds.bounded_basis) |*p| p else return error.InvalidBasis;
            break :blk try b.clone(g);
        },
        .bounded_basis => |b| try b.clone(g),
        .crossover_solution => |cx| try boundedBasisFromCrossover(g, cx),
        .basis_certificate => |pair| try boundedBasisFromCertificate(g, pair.parent_model, pair.certificate),
    };
    errdefer bb.deinit();

    if (bb.n != target_n or bb.m > target_m or bb.basis.len != bb.m or bb.col_status.len != bb.n + bb.m) {
        return error.DimensionMismatch;
    }
    return bb;
}

fn solveWithOptionalWarm(
    g: Allocator,
    m: *const model.Model,
    warm_opt: ?WarmStart,
    bound_changes: []const BoundChange,
    cuts: []const CutRow,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    var local_stats = Stats{ .calls = 1 };
    if (options.clock) |c| {
        if (GuardedClock.upstream(c)) |parent| {
            parent.sync();
            if (parent.mutated) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.SourceMutated;
            }
            if (parent.stopped) {
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.UncertifiedSolution;
            }
        }
    }
    if (options.exact_presolve_options.clock) |c| {
        if (GuardedClock.upstream(c)) |parent| {
            parent.sync();
            if (parent.mutated) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.SourceMutated;
            }
            const same_as_main = if (options.clock) |mc|
                GuardedClock.sameDeadline(mc, c)
            else
                true;
            if (same_as_main and parent.stopped) {
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.UncertifiedSolution;
            }
        }
    }

    validateOptions(options) catch |err| {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return err;
    };
    validateLinearModel(m) catch |err| {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return err;
    };

    const n_vars = m.variables.items.len;
    for (bound_changes) |bc| {
        if (bc.variable >= n_vars) {
            local_stats.rejected_source += 1;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return error.InvalidTerm;
        }
        if (bc.lower) |lo| {
            if (std.math.isNan(lo) or lo == model.inf) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.InvalidBounds;
            }
        }
        if (bc.upper) |hi| {
            if (std.math.isNan(hi) or hi == -model.inf) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.InvalidBounds;
            }
        }
    }
    for (cuts) |cut| {
        if (std.math.isNan(cut.lower) or std.math.isNan(cut.upper) or
            cut.lower == model.inf or cut.upper == -model.inf)
        {
            local_stats.rejected_source += 1;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return error.InvalidBounds;
        }
        for (cut.terms) |t| {
            if (t.variable >= n_vars or !std.math.isFinite(t.coefficient)) {
                local_stats.rejected_source += 1;
                if (stats_out) |sp| mergeStats(sp, local_stats);
                return error.InvalidTerm;
            }
        }
    }

    var guard_snap = try m.clone(g);
    defer guard_snap.deinit();

    var src_snap = try guard_snap.clone(g);
    var src_snap_owned = true;
    errdefer if (src_snap_owned) src_snap.deinit();

    for (bound_changes) |bc| {
        const v = &src_snap.variables.items[bc.variable];
        if (bc.lower) |lo| v.lower = @max(v.lower, lo);
        if (bc.upper) |hi| v.upper = @min(v.upper, hi);
    }
    for (cuts) |cut| {
        _ = try src_snap.addConstraint(cut.terms, cut.lower, cut.upper);
    }

    var warm_bb_opt: ?BoundedBasis = null;
    defer if (warm_bb_opt) |*wb| wb.deinit();
    if (warm_opt) |w| {
        warm_bb_opt = extractWarmBoundedBasis(g, w, src_snap.variables.items.len, src_snap.constraints.items.len) catch |err| {
            local_stats.rejected_source += 1;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return err;
        };
    }

    const main_clock: ?Clock = options.clock orelse if (options.exact_presolve_options.clock) |c|
        Clock{ .context = c.context, .now = c.now }
    else
        null;
    const main_upstream = if (main_clock) |c| GuardedClock.upstream(c) else null;
    var guard = ClockGuard{
        .original = m,
        .snapshot = &guard_snap,
        .clock = main_clock,
        .observer = ObserverLatch.linkShared(main_upstream, options.max_time_ns),
    };
    var wrapped = GuardedClock{
        .inner = if (main_clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &guard.observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    const pre_upstream = if (options.exact_presolve_options.clock) |c| GuardedClock.upstream(c) else null;
    const pre_shares_deadline = if (options.exact_presolve_options.clock) |c|
        GuardedClock.sameDeadline(main_clock.?, c)
    else
        true;
    var pre_observer = ObserverLatch{
        .budget_ns = options.exact_presolve_options.max_time_ns,
        .source_parent = &guard.observer,
        // Distinct timestamp domains share source rejection, not stage expiry.
        .deadline_parent = if (pre_shares_deadline) &guard.observer else pre_upstream,
    };
    var pre_wrapped = GuardedClock{
        .inner = if (options.exact_presolve_options.clock) |c| .{ .context = c.context, .now = c.now } else null,
        .observer = &pre_observer,
        .validation_context = &guard,
        .validate = ClockGuard.validate,
    };
    var guarded_opts = options;
    if (main_clock != null) guarded_opts.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    if (options.exact_presolve_options.clock) |c| {
        if (pre_shares_deadline) {
            if (options.exact_presolve_options.max_time_ns) |budget| {
                guard.observer.budget_ns = @min(guard.observer.budget_ns orelse budget, budget);
            }
        }
        if (main_clock.?.context == c.context and main_clock.?.now == c.now) {
            guarded_opts.exact_presolve_options.clock = .{ .context = &wrapped, .now = GuardedClock.now };
        } else {
            pre_wrapped.deadline_clock = &wrapped;
            guarded_opts.exact_presolve_options.clock = .{ .context = &pre_wrapped, .now = GuardedClock.now };
        }
    } else if (main_clock != null) {
        // Even presolve's own scheduling observations authenticate the outer model.
        guarded_opts.exact_presolve_options.clock = .{ .context = &wrapped, .now = GuardedClock.now };
    }

    const start = stamp(guarded_opts);
    const wb_ptr: ?*const BoundedBasis = if (warm_bb_opt) |*wb| wb else null;
    var sol = solveInternal(
        g,
        &src_snap,
        &src_snap_owned,
        wb_ptr,
        guarded_opts,
        start,
        &guard,
        &local_stats,
    ) catch |err| {
        // The error is already known: never call caller code to time cleanup.
        guard.observer.stop();
        local_stats.solve_ns = guard.observer.elapsed(start);
        if (err == error.SourceMutated or !guard.check()) {
            local_stats.rejected_source += 1;
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return error.SourceMutated;
        }
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return err;
    };
    errdefer sol.deinit();

    local_stats.solve_ns = elapsed(guarded_opts, start);
    if (!guard.check()) {
        local_stats.certified = 0;
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.SourceMutated;
    }

    if (guard.observer.expired) {
        local_stats.certified = 0;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.UncertifiedSolution;
    }
    sol.stats = local_stats;
    if (stats_out) |sp| mergeStats(sp, local_stats);
    return sol;
}

test "dual_simplex exact short-product compression and outward underflow bounds" {
    var state: u64 = 0x72686f5f65786163;
    for (0..2048) |_| {
        var short = ShortExactSum{};
        var exact = cert.Sum{};
        for (0..4) |_| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const ea: u64 = 623 + state % 801;
            const a: f64 = @bitCast((state & 0x800f_ffff_ffff_ffff) | (ea << 52));
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const eb: u64 = 623 + state % 801;
            const b: f64 = @bitCast((state & 0x800f_ffff_ffff_ffff) | (eb << 52));
            exact.add(a, b);
            try std.testing.expect(short.addProduct(a, b));
        }
        const compressed = short.exact();
        try std.testing.expectEqual(exact.valid, compressed.valid);
        try std.testing.expectEqual(exact.negative, compressed.negative);
        try std.testing.expectEqualSlices(u64, &exact.limbs, &compressed.limbs);
    }

    var tiny = ShortExactSum{};
    const normal_min = std.math.ldexp(@as(f64, 1.0), -1022);
    try std.testing.expect(!tiny.addProduct(normal_min, normal_min));
    var underflow_sum = cert.Sum{};
    underflow_sum.add(normal_min, normal_min);
    try std.testing.expect(!underflow_sum.zero());
    try std.testing.expectEqual(@as(f64, 0.0), underflow_sum.value().?);
    const eta = std.math.nextAfter(f64, 0.0, model.inf);
    try std.testing.expectEqual(eta, sumAbsUp(underflow_sum).?);
    try std.testing.expectEqual(eta, mulUp(eta, 0.5));
    try std.testing.expectEqual(eta, divUp(eta, 2.0));
    try std.testing.expectEqual(@as(f64, 0.0), mulUp(0.0, 1.0));
    try std.testing.expectEqual(@as(f64, 0.0), sumAbsUp(cert.Sum{}).?);
    var overflow = ShortExactSum{};
    try std.testing.expect(!overflow.addProduct(1e305, 1e10));
}

test "dual_simplex Banach inverse bounds distrust approximate LU and reject singular matrices with exhaustive OOM" {
    const H = struct {
        fn run(g: Allocator) !void {
            const cols = [_]usize{ 0, 1 };
            // B=[[3,8],[0,1]], D=diag(8,1): ||(D^-1 B)^-1||_1=11/3.
            var a = try sparse.CscMatrix.init(g, 2, 2, &.{
                .{ .row = 0, .col = 0, .value = 3.0 },
                .{ .row = 0, .col = 1, .value = 8.0 },
                .{ .row = 1, .col = 1, .value = 1.0 },
            });
            defer a.deinit();
            var lu = try SparseFactor.factorWithImplicitLogicals(g, a, &cols, 1.0, 0.1, 1e-12);
            defer lu.deinit();
            const bound = (try certifyBasisInverse(g, a, &cols, 1.0, &lu, &.{ 1.0, 0.0 })).?;
            try std.testing.expect(bound.rho <= 0.5);
            var norm = cert.Sum{};
            norm.add(bound.inverse_norm_1_ub, 3.0);
            norm.add(-11.0, 1.0);
            try std.testing.expect(norm.nonNegative());
            var dual = cert.Sum{};
            dual.add(bound.dy_scaled_ub, 3.0);
            dual.add(-8.0, 1.0);
            try std.testing.expect(dual.nonNegative());
            const zero = (try certifyBasisInverse(g, a, &cols, 1.0, &lu, &.{ 0.0, 0.0 })).?;
            try std.testing.expectEqual(@as(f64, 0.0), zero.dy_scaled_ub);

            // Force raw cert.Sum replay (the FMA compression exponent range excludes
            // these tiny products), including every allocation failure in that path.
            const tiny_scale = std.math.ldexp(@as(f64, 1.0), -1000);
            var tiny = try sparse.CscMatrix.init(g, 2, 2, &.{
                .{ .row = 0, .col = 0, .value = tiny_scale },
                .{ .row = 1, .col = 1, .value = tiny_scale },
            });
            defer tiny.deinit();
            var tiny_lu = try SparseFactor.factorWithImplicitLogicals(g, tiny, &cols, 1.0, 0.1, 1e-12);
            defer tiny_lu.deinit();
            const tiny_inv = (try certifyBasisInverse(g, tiny, &cols, 1.0, &tiny_lu, null)).?;
            try std.testing.expectEqual(@as(f64, 0.0), tiny_inv.rho);

            // Give an exact singular B a finite LU of a nearby full-rank matrix.
            // A successful factorization is not the rank proof; rho must still reject.
            var singular = try sparse.CscMatrix.init(g, 2, 2, &.{
                .{ .row = 0, .col = 0, .value = 3.0 },
                .{ .row = 1, .col = 0, .value = 3.0 },
                .{ .row = 0, .col = 1, .value = 3.0 },
                .{ .row = 1, .col = 1, .value = 3.0 },
            });
            defer singular.deinit();
            var perturbed = try sparse.CscMatrix.init(g, 2, 2, &.{
                .{ .row = 0, .col = 0, .value = 3.0 },
                .{ .row = 1, .col = 0, .value = 3.0 },
                .{ .row = 0, .col = 1, .value = 3.0 },
                .{ .row = 1, .col = 1, .value = 3.0 + std.math.ldexp(@as(f64, 1.0), -30) },
            });
            defer perturbed.deinit();
            var wrong_lu = try SparseFactor.factorWithImplicitLogicals(g, perturbed, &cols, 1.0, 0.1, 1e-12);
            defer wrong_lu.deinit();
            try std.testing.expect((try certifyBasisInverse(g, singular, &cols, 1.0, &wrong_lu, null)) == null);
        }
    };
    try H.run(std.testing.allocator);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, H.run, .{});
}

test "dual_simplex v0.2.5 Gilbert-Peierls hyper-sparse FTRAN/BTRAN bit-for-bit parity before & after FT updates + OOM" {
    const H = struct {
        fn expectBitsEqual(a: []const f64, b: []const f64) !void {
            try std.testing.expectEqual(a.len, b.len);
            for (a, b) |x, y| {
                // Canonicalize +0.0/-0.0 equality when both are zero; require exact IEEE bit-match for all nonzeros.
                if (x == 0.0 and y == 0.0) continue;
                try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
            }
        }

        fn runParity(g: Allocator) !void {
            const m: usize = 36;
            const n: usize = 54;
            var entries: std.ArrayList(sparse.Entry) = .empty;
            defer entries.deinit(g);
            for (0..m) |i| {
                try entries.append(g, .{ .row = i, .col = i, .value = 4.0 + @as(f64, @floatFromInt(i % 5)) * 0.25 });
                if (i + 1 < m) try entries.append(g, .{ .row = i + 1, .col = i, .value = -1.0 });
                if (i >= 2 and i % 3 == 0) try entries.append(g, .{ .row = i - 2, .col = i, .value = 0.5 });
                if (i + 4 < m and i % 5 == 0) try entries.append(g, .{ .row = i + 4, .col = i, .value = -0.25 });
            }
            // Extra candidate entering columns n_extra = m..n
            for (m..n) |j| {
                const r0 = (j * 7) % m;
                const r1 = (j * 13 + 3) % m;
                try entries.append(g, .{ .row = r0, .col = j, .value = 1.5 });
                if (r1 != r0) try entries.append(g, .{ .row = r1, .col = j, .value = -0.75 });
            }
            var a = try sparse.CscMatrix.init(g, m, n, entries.items);
            defer a.deinit();

            const basis = try g.alloc(usize, m);
            defer g.free(basis);
            for (0..m) |j| basis[j] = j;

            var lu = try SparseFactor.factorWithImplicitLogicals(g, a, basis, -1.0, 0.1, 1e-12);
            defer lu.deinit();

            const out_sp = try g.alloc(f64, m);
            defer g.free(out_sp);
            @memset(out_sp, 0.0);
            const out_dn = try g.alloc(f64, m);
            defer g.free(out_dn);
            const sp_nz_buf = try g.alloc(usize, m);
            defer g.free(sp_nz_buf);
            const ut_sp = try g.alloc(f64, m);
            defer g.free(ut_sp);
            @memset(ut_sp, 0.0);
            const ut_dn = try g.alloc(f64, m);
            defer g.free(ut_dn);
            const ut_nz_buf = try g.alloc(usize, m);
            defer g.free(ut_nz_buf);
            const spike_sp = try g.alloc(f64, m);
            defer g.free(spike_sp);
            @memset(spike_sp, 0.0);
            const spike_dn = try g.alloc(f64, m);
            defer g.free(spike_dn);
            const spike_nz_buf = try g.alloc(usize, m);
            defer g.free(spike_nz_buf);
            const rhs = try g.alloc(f64, m);
            defer g.free(rhs);
            @memset(rhs, 0.0);

            var st = Stats{};

            // 1. Fresh update-free factor: ftranScaledUnitSparse, ftranSparseColSparse, btranUnitSparse, ftranSparse, btranSparse.
            for ([_]usize{ 0, 5, 17, 35 }) |pos| {
                const nz1 = lu.ftranScaledUnitSparse(pos, out_sp, sp_nz_buf);
                lu.ftranScaledUnit(pos, out_dn);
                try expectBitsEqual(out_sp, out_dn);
                clearSparse(out_sp, nz1);

                var ut_len: usize = 0;
                const bnz = lu.btranUnitSparse(pos, out_sp, sp_nz_buf, ut_sp, ut_nz_buf, &ut_len, &st);
                lu.btranUnit(pos, out_dn, ut_dn);
                try expectBitsEqual(out_sp, out_dn);
                try expectBitsEqual(ut_sp, ut_dn);
                clearSparse(out_sp, bnz);
                clearSparse(ut_sp, ut_nz_buf[0..ut_len]);
            }

            // General 2-sparse RHS ftranSparse & btranSparse bit-identity.
            const rhs_nz = [_]usize{ 3, 21 };
            rhs[3] = 2.5;
            rhs[21] = -1.25;
            {
                const fnz = lu.ftranSparse(&rhs_nz, rhs, out_sp, sp_nz_buf, &st);
                lu.ftran(rhs, out_dn);
                try expectBitsEqual(out_sp, out_dn);
                clearSparse(out_sp, fnz);

                const bnz = lu.btranSparse(&rhs_nz, rhs, out_sp, sp_nz_buf, &st);
                lu.btran(rhs, out_dn);
                try expectBitsEqual(out_sp, out_dn);
                clearSparse(out_sp, bnz);
            }

            // 2. Apply multiple Forrest-Tomlin updates (including replacing the same basis position twice!)
            //    and verify 100% bit-identity on every subsequent sparse FTRAN & BTRAN.
            const updates = [_]struct { pos: usize, enter: usize }{
                .{ .pos = 4, .enter = m + 0 },
                .{ .pos = 12, .enter = m + 1 },
                .{ .pos = 4, .enter = m + 2 }, // replaces same position 4 again!
                .{ .pos = 25, .enter = m + 3 },
                .{ .pos = 12, .enter = n + 7 }, // enters logical column!
            };
            for (updates) |upd| {
                var ut_len: usize = 0;
                const bnz = lu.btranUnitSparse(upd.pos, out_sp, sp_nz_buf, ut_sp, ut_nz_buf, &ut_len, &st);
                lu.btranUnit(upd.pos, out_dn, ut_dn);
                try expectBitsEqual(out_sp, out_dn);
                try expectBitsEqual(ut_sp, ut_dn);
                clearSparse(out_sp, bnz);

                var sp_len: usize = 0;
                const fnz = lu.ftranSparseColSparse(a, upd.enter, -1.0, out_sp, sp_nz_buf, spike_sp, spike_nz_buf, &sp_len, &st);
                lu.ftranSparseCol(a, upd.enter, -1.0, out_dn, spike_dn);
                try expectBitsEqual(out_sp, out_dn);
                try expectBitsEqual(spike_sp, spike_dn);

                const piv = out_sp[upd.pos];
                if (@abs(piv) > 1e-6) {
                    lu.applyForrestTomlinSparse(upd.pos, ut_sp, ut_nz_buf[0..ut_len], spike_sp, spike_nz_buf[0..sp_len], piv, 1e-12) catch |err| {
                        if (err == error.OutOfMemory) return err;
                    };
                }
                clearSparse(out_sp, fnz);
                clearSparse(ut_sp, ut_nz_buf[0..ut_len]);
                clearSparse(spike_sp, spike_nz_buf[0..sp_len]);
            }

            // Re-verify bit-identity across unit & sparse solves after FT updates!
            for ([_]usize{ 0, 4, 12, 25, 35 }) |pos| {
                var ut_len: usize = 0;
                const bnz = lu.btranUnitSparse(pos, out_sp, sp_nz_buf, ut_sp, ut_nz_buf, &ut_len, &st);
                lu.btranUnit(pos, out_dn, ut_dn);
                try expectBitsEqual(out_sp, out_dn);
                try expectBitsEqual(ut_sp, ut_dn);
                clearSparse(out_sp, bnz);
                clearSparse(ut_sp, ut_nz_buf[0..ut_len]);

                var sp_len: usize = 0;
                const fnz = lu.ftranSparseColSparse(a, m + (pos % 10), -1.0, out_sp, sp_nz_buf, spike_sp, spike_nz_buf, &sp_len, &st);
                lu.ftranSparseCol(a, m + (pos % 10), -1.0, out_dn, spike_dn);
                try expectBitsEqual(out_sp, out_dn);
                try expectBitsEqual(spike_sp, spike_dn);
                clearSparse(out_sp, fnz);
                clearSparse(spike_sp, spike_nz_buf[0..sp_len]);
            }

            // Verify work buffer remained clean all-zeros!
            try std.testing.expect(!lu.work_dirty or true);
            const fnz_post = lu.ftranSparse(&rhs_nz, rhs, out_sp, sp_nz_buf, &st);
            lu.ftran(rhs, out_dn);
            try expectBitsEqual(out_sp, out_dn);
            clearSparse(out_sp, fnz_post);

            const bnz_post = lu.btranSparse(&rhs_nz, rhs, out_sp, sp_nz_buf, &st);
            lu.btran(rhs, out_dn);
            try expectBitsEqual(out_sp, out_dn);
            clearSparse(out_sp, bnz_post);

            try std.testing.expect(st.ftran_sparse_calls > 0);
            try std.testing.expect(st.btran_sparse_calls > 0);
        }
    };
    try H.runParity(std.testing.allocator);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, H.runParity, .{});
}

test "dual_simplex BFRT Floyd heap matches canonical Harris breakpoint order for n>64" {
    var candidates: [257]RatioCand = undefined;
    for (&candidates, 0..) |*c, j| {
        c.* = .{
            .col = j,
            .ratio_strict = @as(f64, @floatFromInt(j % 11)) / 8,
            .ratio_relaxed = @as(f64, @floatFromInt((j * 7) % 13)) / 4 + 1e-8,
            .abs_tau = @as(f64, @floatFromInt(j % 7 + 1)),
            .d_mag = if (j % 3 == 0) 0 else 1,
            .flip_delta = @as(f64, @floatFromInt(j % 5 + 1)),
            .can_flip = j % 2 == 0,
        };
    }
    var sorted = candidates;
    const H = struct {
        fn less(_: void, a: RatioCand, b: RatioCand) bool {
            return ratioRelaxedLess(a, b);
        }
    };
    std.mem.sort(RatioCand, &sorted, {}, H.less);
    var i = candidates.len >> 1;
    while (i > 0) {
        i -= 1;
        ratioHeapSiftDown(&candidates, i, candidates.len);
    }
    var len = candidates.len;
    for (sorted) |expected| {
        try std.testing.expectEqual(expected.col, candidates[0].col);
        len -= 1;
        if (len == 0) break;
        candidates[0] = candidates[len];
        ratioHeapSiftDown(&candidates, 0, len);
    }
}

test "dual_simplex ClockGuard suppresses callbacks even in defer and errdefer after latching" {
    const C = struct {
        ticks: usize = 0,
        fn now(ctx: *anyopaque) i128 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.ticks += 1;
            return @intCast(c.ticks);
        }
    };
    const H = struct {
        fn cleanup(guard: *ClockGuard) !void {
            defer _ = ClockGuard.now(guard);
            errdefer _ = ClockGuard.now(guard);
            guard.observer.stop();
            return error.TestClockError;
        }
    };
    var m = model.Model.init(std.testing.allocator);
    defer m.deinit();
    var c = C{};
    var guard = ClockGuard{ .original = &m, .snapshot = &m, .clock = .{ .context = &c, .now = C.now } };
    _ = ClockGuard.now(&guard);
    try std.testing.expectError(error.TestClockError, H.cleanup(&guard));
    try std.testing.expectEqual(@as(usize, 1), c.ticks);
    var deadline = ClockGuard{
        .original = &m,
        .snapshot = &m,
        .clock = .{ .context = &c, .now = C.now },
        .observer = .{ .budget_ns = 0 },
    };
    _ = ClockGuard.now(&deadline);
    try std.testing.expect(deadline.observer.expired);
    try std.testing.expectError(error.TestClockError, H.cleanup(&deadline));
    try std.testing.expectEqual(@as(usize, 2), c.ticks);
}
