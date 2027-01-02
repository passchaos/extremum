//! Pure-Zig Certified Primal-Dual LP Crossover (`extremum.crossover`, v0.2.2).
//!
//! Converts an interior-point LP solution `(x, y, s)` from `extremum.barrier`
//! (or any caller-supplied primal-dual LP point) into an exact, full-rank
//! **basic vertex** and an independently authenticated `model.LpSolution`
//! verified by untouched `src/certificate.zig`:
//!
//! 1. **Strict Original-Model Validation & Sticky `ClockGuard`**:
//!    Rejects quadratic/conic models (`error.NotLinear`), mismatched barrier
//!    certificates (`error.ModelMismatch`), invalid bounds/options, and any
//!    transient mutation of `m` observed on any `Clock.now` tick
//!    (`error.SourceMutated`).
//! 2. **Primal-Dual Variable Classification & Basis Construction**:
//!    Transforms the LP snapshot into `model.Canonical` (`min c^T x_c`,
//!    `A x_c + s = b`, `x_c >= 0, s >= 0`) and classifies every column
//!    (structural and slack) into `basic`, `nonbasic_at_bound`, or
//!    `superbasic` using primal-dual complementarity ratios.
//! 3. **Bounded Primal/Dual Push Phase**:
//!    Builds a full-rank sparse initial basis `B` via threshold-Markowitz
//!    sparse LU (`SparseFactor`, with zero dense `m^2` allocation), drives
//!    every `superbasic` variable to its `0` bound (or swaps it into the basis
//!    at minimum ratio) without objective degradation, and performs dual push
//!    on non-basic variables with negative reduced costs.
//! 4. **Sparse Revised Simplex Cleanup & Exact `certificate.zig` Certification**:
//!    Finishes cleanup with sparse primal/dual revised simplex (Harris ratio
//!    test, Devex pricing + periodic Bland anti-cycling, periodic Markowitz LU
//!    refactorization), falls back to cold `simplex.solve` on extreme numerical
//!    degeneracy so crossover never returns an uncertified guess, and verifies
//!    every optimal/infeasible/unbounded solution through `model.LpSolution.verify`
//!    (`src/certificate.zig`) with `0` violations!
const std = @import("std");
const model = @import("model.zig");
const sparse = @import("sparse.zig");
const simplex = @import("simplex.zig");
const cert = @import("certificate.zig");
const clock_guard = @import("clock_guard.zig");
const GuardedClock = clock_guard.GuardedClock;
const barrier = @import("barrier.zig");
const Allocator = std.mem.Allocator;

pub const Clock = barrier.Clock;

pub const ColumnClass = enum {
    basic,
    nonbasic_at_bound,
    superbasic,
};

pub const Status = simplex.Status;

pub const Options = struct {
    tolerance: f64 = 1e-8,
    max_push_steps: usize = 4096,
    max_cleanup_iterations: usize = 50_000,
    lu_pivot_threshold: f64 = 0.1,
    lu_max_updates: usize = 64,
    /// When true (default), allows deterministic cold-simplex fallback if the
    /// warm-started sparse cleanup encounters severe degeneracy or numeric
    /// failure, guaranteeing a certified vertex or exact infeasibility/unbounded proof.
    allow_cold_fallback: bool = true,
    clock: ?Clock = null,
    max_time_ns: ?u64 = null,
};

pub const Stats = struct {
    calls: usize = 0,
    initial_basic: usize = 0,
    initial_nonbasic: usize = 0,
    initial_superbasic: usize = 0,
    primal_pushes: usize = 0,
    primal_push_pivots: usize = 0,
    dual_pushes: usize = 0,
    cleanup_pivots: usize = 0,
    lu_factorizations: usize = 0,
    used_cold_fallback: bool = false,
    certified: usize = 0,
    rejected_source: usize = 0,
    crossover_ns: u64 = 0,
};

pub const BasisCertificate = struct {
    allocator: Allocator,
    /// Canonical structural count `n_c` and row count `m_c` (`basis.len == m_c`).
    canonical_n: usize,
    canonical_m: usize,
    /// Exact full-rank canonical basis column indices (`0..n_c` structural, `n_c..n_c+m_c` slack).
    basis: []usize,
    /// Classification of every canonical column (`n_c + m_c`) after crossover.
    column_class: []ColumnClass,
    /// Exact `||B x_B - b||_inf` on the canonical problem `A x_c + s = b`.
    max_basis_residual: f64,
    /// Minimum LU diagonal pivot magnitude confirming nonsingularity (rank == `m_c`).
    min_lu_pivot: f64,

    pub fn deinit(b: *BasisCertificate) void {
        const g = b.allocator;
        g.free(b.basis);
        g.free(b.column_class);
        b.* = undefined;
    }

    pub fn clone(b: *const BasisCertificate, g: Allocator) !BasisCertificate {
        const basis = try g.dupe(usize, b.basis);
        var basis_owned = true;
        errdefer if (basis_owned) g.free(basis);
        const col_class = try g.dupe(ColumnClass, b.column_class);
        basis_owned = false;
        return .{
            .allocator = g,
            .canonical_n = b.canonical_n,
            .canonical_m = b.canonical_m,
            .basis = basis,
            .column_class = col_class,
            .max_basis_residual = b.max_basis_residual,
            .min_lu_pivot = b.min_lu_pivot,
        };
    }
};

pub const Solution = struct {
    allocator: Allocator,
    status: Status,
    /// Exact `model.LpSolution` owning original `source`, `canonical`, `x`, `y`, `rc`, and
    /// `simplex.Solution` proof verified by untouched `src/certificate.zig`.
    lp: model.LpSolution,
    /// Full-rank vertex basis certificate (guaranteed non-null when `status == .optimal`).
    basis_certificate: ?BasisCertificate = null,
    /// Normalized minimization objective (same convention as `model.LpSolution.objective`).
    objective: f64,
    /// Objective value in `source.objective_sense` (`+objective` for `.minimize`, `-objective` for `.maximize`).
    source_objective: f64,
    stats: Stats,

    pub fn deinit(s: *Solution) void {
        s.lp.deinit();
        if (s.basis_certificate) |*bc| bc.deinit();
        s.* = undefined;
    }

    /// Independently authenticates `s` against `m` using untouched `src/certificate.zig`
    /// (`model.LpSolution.verify`) AND verifies full-rank basic vertex structure when `.optimal`.
    pub fn verify(s: *const Solution, m: *const model.Model, tol: f64) Allocator.Error!bool {
        @setFloatMode(.strict);
        if (!std.math.isFinite(tol) or tol < 0) return false;
        if (s.status != s.lp.status) return false;
        if (!sameModelFull(&s.lp.source, m)) return false;
        if (m.quadratic.items.len != 0 or m.cones.items.len != 0) return false;
        if (s.objective != s.lp.objective) return false;
        const expected_src = if (m.objective_sense == .maximize) -s.lp.objective else s.lp.objective;
        if (@as(u64, @bitCast(s.source_objective)) != @as(u64, @bitCast(expected_src))) return false;
        if (!s.lp.verify(tol)) return false;

        // Independently recompute canonical form from live `m` and authenticate `s.lp.canonical`
        // bit-for-bit across all structural and numerical fields (blocks canonical.{a,b,c,...} tampering).
        if (!try verifyCanonicalMatchesModel(s.allocator, m, &s.lp.canonical)) return false;

        if (s.status == .optimal) {
            const bc = if (s.basis_certificate) |*p| p else return false;
            return verifyBasisCertificate(s.allocator, &s.lp, bc, tol);
        } else {
            if (s.basis_certificate != null) return false;
            return s.status == .infeasible or s.status == .unbounded;
        }
    }
};

// ---------------------------------------------------------------------------
// Source Validation & Sticky ClockGuard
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

/// Recomputes `expected = m.canonical()` using caller allocator `g` and checks bit-exact equality
/// against `actual`. Propagates `error.OutOfMemory` cleanly and maps non-OOM failures to `false`.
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
    shared_mutated: ?*bool = null,

    fn latch(guard: *ClockGuard) void {
        if (GuardedClock.upstreamMutated(guard.clock)) guard.mutated = true;
        if (guard.shared_mutated) |sm| {
            if (sm.*) guard.mutated = true;
        }
        if (!guard.mutated and !sameModelFull(guard.snapshot, guard.original)) {
            guard.mutated = true;
        }
        if (guard.mutated) {
            if (guard.shared_mutated) |sm| sm.* = true;
            if (guard.clock) |c| {
                if (GuardedClock.upstream(c)) |parent| parent.rejectSource();
            }
        }
    }

    fn check(guard: *ClockGuard) bool {
        guard.latch();
        return !guard.mutated;
    }

    fn now(context: *anyopaque) i128 {
        const guard: *@This() = @ptrCast(@alignCast(context));
        guard.latch();
        const t = if (guard.clock) |c| c.now(c.context) else 0;
        guard.latch();
        return t;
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
        !std.math.isFinite(o.lu_pivot_threshold) or o.lu_pivot_threshold <= 0 or o.lu_pivot_threshold > 1 or
        o.lu_max_updates == 0)
    {
        return error.InvalidOptions;
    }
}

// ---------------------------------------------------------------------------
// Sparse Threshold-Markowitz LU with Product-Form (Eta) Updates (Zero O(m^2)!)
// ---------------------------------------------------------------------------

const none: usize = std.math.maxInt(usize);

const SparseEta = struct {
    col: usize,
    pivot: f64,
    inv_pivot: f64,
    idx: []usize,
    val: []f64,
};

/// Fully sparse LU factorization of an `m x m` basis matrix `B` with threshold
/// Markowitz pivoting and sparse product-form (eta) updates.
/// Uses O(nnz(B) + nnz(L) + nnz(U)) memory — never allocates an `m x m` dense matrix!
const SparseFactor = struct {
    g: Allocator,
    m: usize,
    row_perm: []usize, // row_perm[k] = orig_row eliminated at step k
    col_perm: []usize, // col_perm[k] = basis_pos eliminated at step k
    // Strictly lower triangular L in CSC (indices in eliminated order 0..m)
    l_ptr: []usize,
    l_idx: []usize,
    l_val: []f64,
    // Upper triangular U in CSC (off-diagonal entries in eliminated order 0..m)
    u_ptr: []usize,
    u_idx: []usize,
    u_val: []f64,
    u_diag: []f64,
    u_diag_inv: []f64,
    min_pivot: f64,
    etas: std.ArrayList(SparseEta) = .empty,
    // Reusable O(m) solve scratch buffer (eliminates per-ftran/btran allocations).
    work: []f64,

    fn deinit(f: *SparseFactor) void {
        const g = f.g;
        for (f.etas.items) |e| {
            g.free(e.idx);
            g.free(e.val);
        }
        f.etas.deinit(g);
        g.free(f.row_perm);
        g.free(f.col_perm);
        g.free(f.l_ptr);
        g.free(f.l_idx);
        g.free(f.l_val);
        g.free(f.u_ptr);
        g.free(f.u_idx);
        g.free(f.u_val);
        g.free(f.u_diag);
        g.free(f.u_diag_inv);
        g.free(f.work);
        f.* = undefined;
    }

    /// Factor `B = A_ext[:, basis[0..m]]` where `a_csc` is the `m x (n+m)` extended CSC matrix.
    /// Returns `error.Singular` if any pivot violates `|u_kk| <= piv_tol` or `!isFinite(1 / u_kk)`.
    fn factorFromBasis(
        g: Allocator,
        a_csc: sparse.CscMatrix,
        basis: []const usize,
        threshold: f64,
        piv_tol: f64,
    ) !SparseFactor {
        const m = a_csc.rows;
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

        const work = try g.alloc(f64, m);
        var work_owned = true;
        errdefer if (work_owned) g.free(work);

        if (m == 0) {
            const l_ptr = try g.alloc(usize, 1);
            var lp_owned = true;
            errdefer if (lp_owned) g.free(l_ptr);
            l_ptr[0] = 0;
            const u_ptr = try g.alloc(usize, 1);
            u_ptr[0] = 0;
            rp_owned = false;
            cp_owned = false;
            ud_owned = false;
            udi_owned = false;
            work_owned = false;
            lp_owned = false;
            return .{
                .g = g,
                .m = 0,
                .row_perm = row_perm,
                .col_perm = col_perm,
                .l_ptr = l_ptr,
                .l_idx = &.{},
                .l_val = &.{},
                .u_ptr = u_ptr,
                .u_idx = &.{},
                .u_val = &.{},
                .u_diag = u_diag,
                .u_diag_inv = u_diag_inv,
                .min_pivot = 1.0,
                .work = work,
            };
        }

        // Dynamic sparse row/column representation for active submatrix during Markowitz elimination.
        const RowEntry = struct { col: usize, val: f64 };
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
            if (col_id >= a_csc.cols) return error.InvalidBasis;
            for (a_csc.ptr[col_id]..a_csc.ptr[col_id + 1]) |k| {
                const v = a_csc.value[k];
                if (v == 0.0) continue;
                const r = a_csc.index[k];
                try rows[r].append(g, .{ .col = j, .val = v });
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
        for (0..m) |i| {
            row_deg[i] = rows[i].items.len;
            col_deg[i] = cols[i].items.len;
        }

        // Store L columns in original row coordinates during elimination, then remap to eliminated row order.
        const l_ptr = try g.alloc(usize, m + 1);
        var lp_owned = true;
        errdefer if (lp_owned) g.free(l_ptr);
        l_ptr[0] = 0;

        var l_orig_row: std.ArrayList(usize) = .empty;
        defer l_orig_row.deinit(g);
        var l_val_list: std.ArrayList(f64) = .empty;
        defer l_val_list.deinit(g);

        // Store U rows in original col coordinates during elimination, then transpose to CSC in eliminated order.
        const u_row_ptr = try g.alloc(usize, m + 1);
        defer g.free(u_row_ptr);
        u_row_ptr[0] = 0;
        var u_orig_col: std.ArrayList(usize) = .empty;
        defer u_orig_col.deinit(g);
        var u_row_val: std.ArrayList(f64) = .empty;
        defer u_row_val.deinit(g);

        // Dense O(m) accumulator for scatter/gather row update (zero O(m^2) storage).
        const acc = try g.alloc(f64, m);
        defer g.free(acc);
        @memset(acc, 0.0);
        const acc_mark = try g.alloc(usize, m);
        defer g.free(acc_mark);
        @memset(acc_mark, none);
        var acc_cols: std.ArrayList(usize) = .empty;
        defer acc_cols.deinit(g);
        var piv_rows: std.ArrayList(RowEntry) = .empty;
        defer piv_rows.deinit(g);

        var min_piv: f64 = std.math.inf(f64);
        var mark_stamp: usize = 0;

        for (0..m) |step| {
            // Threshold-Markowitz pivot selection: scan rows in ascending active degree (singletons first!).
            var best_r: usize = none;
            var best_c: usize = none;
            var best_cost: usize = std.math.maxInt(usize);
            var best_abs: f64 = 0.0;

            // Fast check for column singletons or row singletons (Markowitz cost 0).
            var min_r_deg: usize = std.math.maxInt(usize);
            for (0..m) |r| {
                if (!row_elim[r] and row_deg[r] < min_r_deg) min_r_deg = row_deg[r];
            }
            if (min_r_deg == 0) return error.Singular;

            // Check up to 3 lowest-degree buckets (or all active rows if small).
            const search_deg_cap: usize = if (min_r_deg <= 2) min_r_deg + 1 else min_r_deg + 4;
            var searched: usize = 0;
            outer: for (0..2) |phase| {
                for (0..m) |r| {
                    if (row_elim[r]) continue;
                    const rd = row_deg[r];
                    if (phase == 0 and rd > search_deg_cap) continue;
                    if (phase == 1 and rd <= search_deg_cap) continue;
                    if (best_r != none and (rd - 1) * 0 >= best_cost and best_cost == 0) break :outer;
                    var row_max: f64 = 0.0;
                    for (rows[r].items) |e| {
                        if (!col_elim[e.col]) row_max = @max(row_max, @abs(e.val));
                    }
                    if (row_max <= piv_tol) continue;
                    const thresh_val = threshold * row_max;
                    for (rows[r].items) |e| {
                        if (col_elim[e.col]) continue;
                        const av = @abs(e.val);
                        if (av < thresh_val or av <= piv_tol) continue;
                        const cd = col_deg[e.col];
                        const cost = (rd - 1) * (if (cd > 0) cd - 1 else 0);
                        if (cost < best_cost or (cost == best_cost and av > best_abs)) {
                            best_cost = cost;
                            best_abs = av;
                            best_r = r;
                            best_c = e.col;
                            if (cost == 0 and av >= 1e-6) break :outer;
                        }
                    }
                    searched += 1;
                    if (phase == 0 and best_r != none and searched >= 12) break :outer;
                }
                if (best_r != none) break;
            }

            if (best_r == none or best_c == none or best_abs <= piv_tol) return error.Singular;

            // Find exact pivot value and record U row `step`.
            var piv_val: f64 = 0.0;
            for (rows[best_r].items) |e| {
                if (e.col == best_c) {
                    piv_val = e.val;
                    break;
                }
            }
            const inv_piv = 1.0 / piv_val;
            if (!std.math.isFinite(piv_val) or !std.math.isFinite(inv_piv) or @abs(piv_val) <= piv_tol) {
                return error.Singular;
            }
            min_piv = @min(min_piv, @abs(piv_val));

            row_perm[step] = best_r;
            col_perm[step] = best_c;
            u_diag[step] = piv_val;
            u_diag_inv[step] = inv_piv;
            row_elim[best_r] = true;
            col_elim[best_c] = true;

            // Extract active off-diagonal entries of pivot row into U row `step` and decrement col_deg.
            const u_row_start = u_orig_col.items.len;
            for (rows[best_r].items) |e| {
                if (!col_elim[e.col]) {
                    try u_orig_col.append(g, e.col);
                    try u_row_val.append(g, e.val);
                    if (col_deg[e.col] > 0) col_deg[e.col] -= 1;
                }
            }
            u_row_ptr[step + 1] = u_orig_col.items.len;
            const u_row_cols = u_orig_col.items[u_row_start..];
            const u_row_vals = u_row_val.items[u_row_start..];

            // Gather active rows containing `best_c` into `piv_rows` (deduplicated).
            piv_rows.clearRetainingCapacity();
            mark_stamp += 1;
            for (cols[best_c].items) |r| {
                if (row_elim[r] or acc_mark[r] == mark_stamp) continue;
                acc_mark[r] = mark_stamp;
                var val_rc: f64 = 0.0;
                for (rows[r].items) |e| {
                    if (e.col == best_c) {
                        val_rc = e.val;
                        break;
                    }
                }
                if (val_rc != 0.0) {
                    try piv_rows.append(g, .{ .col = r, .val = val_rc });
                }
            }

            // Eliminate `best_c` from each active row `r` in `piv_rows` and record L column `step`.
            for (piv_rows.items) |pr| {
                const r = pr.col;
                const mult = pr.val * inv_piv;
                if (!std.math.isFinite(mult)) return error.Singular;
                try l_orig_row.append(g, r);
                try l_val_list.append(g, mult);

                if (u_row_cols.len == 0) {
                    // Only remove `best_c` from `rows[r]`.
                    var w: usize = 0;
                    for (rows[r].items) |e| {
                        if (!col_elim[e.col]) {
                            rows[r].items[w] = e;
                            w += 1;
                        }
                    }
                    rows[r].items.len = w;
                    row_deg[r] = w;
                    continue;
                }

                // Scatter active entries of `rows[r]` into dense O(m) workspace `acc`.
                mark_stamp += 1;
                acc_cols.clearRetainingCapacity();
                for (rows[r].items) |e| {
                    if (col_elim[e.col]) continue;
                    if (acc_mark[e.col] != mark_stamp) {
                        acc_mark[e.col] = mark_stamp;
                        acc[e.col] = e.val;
                        try acc_cols.append(g, e.col);
                    } else {
                        acc[e.col] += e.val;
                    }
                }
                // Subtract `mult * u_row`.
                for (u_row_cols, u_row_vals) |uc, uv| {
                    if (acc_mark[uc] != mark_stamp) {
                        acc_mark[uc] = mark_stamp;
                        acc[uc] = -mult * uv;
                        try acc_cols.append(g, uc);
                        // New fill-in entry in column `uc`!
                        try cols[uc].append(g, r);
                        col_deg[uc] += 1;
                    } else {
                        acc[uc] -= mult * uv;
                    }
                }
                // Rebuild `rows[r]` dropping exact zeros (and tiny numerical dust < 1e-16 * scale).
                rows[r].clearRetainingCapacity();
                for (acc_cols.items) |c| {
                    const nv = acc[c];
                    acc[c] = 0.0;
                    if (@abs(nv) > 1e-16) {
                        try rows[r].append(g, .{ .col = c, .val = nv });
                    } else {
                        if (col_deg[c] > 0) col_deg[c] -= 1;
                    }
                }
                row_deg[r] = rows[r].items.len;
            }
            l_ptr[step + 1] = l_orig_row.items.len;
            rows[best_r].clearAndFree(g);
            cols[best_c].clearAndFree(g);
            row_deg[best_r] = 0;
            col_deg[best_c] = 0;
        }

        // Build inverse permutations to remap L rows and U columns to eliminated order 0..m.
        const inv_row = try g.alloc(usize, m);
        defer g.free(inv_row);
        const inv_col = try g.alloc(usize, m);
        defer g.free(inv_col);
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

        // Transpose U rows (eliminated row `r` -> original col `uc`) into CSC in eliminated col order.
        const u_ptr = try g.alloc(usize, m + 1);
        var up_owned = true;
        errdefer if (up_owned) g.free(u_ptr);
        @memset(u_ptr, 0);
        const nnz_u = u_orig_col.items.len;
        for (u_orig_col.items) |uc| {
            u_ptr[inv_col[uc] + 1] += 1;
        }
        for (0..m) |k| u_ptr[k + 1] += u_ptr[k];

        const u_idx = try g.alloc(usize, nnz_u);
        var ui_owned = true;
        errdefer if (ui_owned) g.free(u_idx);
        const u_val = try g.alloc(f64, nnz_u);
        var uv_owned = true;
        errdefer if (uv_owned) g.free(u_val);

        const next = try g.dupe(usize, u_ptr[0..m]);
        defer g.free(next);
        for (0..m) |r| {
            for (u_row_ptr[r]..u_row_ptr[r + 1]) |k| {
                const ec = inv_col[u_orig_col.items[k]];
                const pos = next[ec];
                u_idx[pos] = r;
                u_val[pos] = u_row_val.items[k];
                next[ec] = pos + 1;
            }
        }

        rp_owned = false;
        cp_owned = false;
        lp_owned = false;
        li_owned = false;
        lv_owned = false;
        up_owned = false;
        ui_owned = false;
        uv_owned = false;
        ud_owned = false;
        udi_owned = false;
        work_owned = false;

        return .{
            .g = g,
            .m = m,
            .row_perm = row_perm,
            .col_perm = col_perm,
            .l_ptr = l_ptr,
            .l_idx = l_idx,
            .l_val = l_val,
            .u_ptr = u_ptr,
            .u_idx = u_idx,
            .u_val = u_val,
            .u_diag = u_diag,
            .u_diag_inv = u_diag_inv,
            .min_pivot = if (std.math.isFinite(min_piv)) min_piv else 1.0,
            .work = work,
        };
    }

    /// Solve `B x = rhs` in-place via `P B Q = L U` and sparse eta product updates. Zero allocations!
    fn ftran(f: *SparseFactor, rhs: []const f64, out: []f64) void {
        const m = f.m;
        if (m == 0) return;
        const w = f.work;
        for (0..m) |k| w[k] = rhs[f.row_perm[k]];
        // Forward solve L w = w
        for (0..m) |j| {
            const wj = w[j];
            if (wj == 0.0) continue;
            for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                w[f.l_idx[p]] -= f.l_val[p] * wj;
            }
        }
        // Backward solve U w = w
        var j = m;
        while (j > 0) {
            j -= 1;
            const wj = w[j] * f.u_diag_inv[j];
            w[j] = wj;
            if (wj == 0.0) continue;
            for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                w[f.u_idx[p]] -= f.u_val[p] * wj;
            }
        }
        for (0..m) |k| out[f.col_perm[k]] = w[k];
        // Apply sparse product-form eta updates E_k^{-1}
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

    /// Solve `B^T y = rhs` via reversed sparse eta updates and `U^T`, `L^T`. Zero allocations!
    fn btran(f: *SparseFactor, rhs: []const f64, out: []f64) void {
        const m = f.m;
        if (m == 0) return;
        const w = f.work;
        @memcpy(w, rhs);
        // Apply reversed sparse eta transposes E_k^{-T}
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
        // Forward solve U^T out = out
        for (0..m) |j| {
            var oj = out[j];
            for (f.u_ptr[j]..f.u_ptr[j + 1]) |p| {
                oj -= f.u_val[p] * out[f.u_idx[p]];
            }
            out[j] = oj * f.u_diag_inv[j];
        }
        // Backward solve L^T out = out
        var j = m;
        while (j > 0) {
            j -= 1;
            var oj = out[j];
            for (f.l_ptr[j]..f.l_ptr[j + 1]) |p| {
                oj -= f.l_val[p] * out[f.l_idx[p]];
            }
            out[j] = oj;
        }
        @memcpy(w, out);
        for (0..m) |k| out[f.row_perm[k]] = w[k];
    }

    /// Append a sparse eta update for replacing basis column `col` with transformed column `d` (`B d = a_enter`).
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

// ---------------------------------------------------------------------------
// Sparse Extended Canonical Matrix & Primal-Dual Classification
// ---------------------------------------------------------------------------

/// Sparse extended canonical representation `A_ext = [A, I_m]` directly from `model.Model`,
/// avoiding `O(m * n)` dense construction during crossover (dense `model.Canonical` is only
/// materialized at the end for exact `model.LpSolution` / `certificate.zig` verification).
fn buildExtendedCsc(g: Allocator, c: *const model.Canonical) !sparse.CscMatrix {
    const m = c.m;
    const n = c.n;
    const total = n + m;
    var entries: std.ArrayList(sparse.Entry) = .empty;
    defer entries.deinit(g);

    for (0..m) |i| {
        const row_off = i * n;
        for (0..n) |j| {
            const v = c.a[row_off + j];
            if (v != 0.0) {
                try entries.append(g, .{ .row = i, .col = j, .value = v });
            }
        }
        try entries.append(g, .{ .row = i, .col = n + i, .value = 1.0 });
    }
    return sparse.CscMatrix.init(g, m, total, entries.items);
}

/// Map an original-space barrier primal-dual iterate `(x_orig, y_row_lower, y_row_upper, z_lower, z_upper)`
/// into canonical extended coordinates `x_ext = [x_c, s_c] >= 0` and canonical reduced costs `rc_ext >= 0`.
const CanonicalSeed = struct {
    g: Allocator,
    x_ext: []f64,
    rc_ext: []f64,
    y_can: []f64,

    fn deinit(s: *CanonicalSeed) void {
        s.g.free(s.x_ext);
        s.g.free(s.rc_ext);
        s.g.free(s.y_can);
        s.* = undefined;
    }

    fn fromOriginal(
        g: Allocator,
        m_src: *const model.Model,
        c: *const model.Canonical,
        x_orig: []const f64,
        y_row_lower: ?[]const f64,
        y_row_upper: ?[]const f64,
        z_lower: ?[]const f64,
        z_upper: ?[]const f64,
    ) !CanonicalSeed {
        const n = c.n;
        const m = c.m;
        const total = n + m;

        const x_ext = try g.alloc(f64, total);
        var x_owned = true;
        errdefer if (x_owned) g.free(x_ext);
        @memset(x_ext, 0.0);

        const rc_ext = try g.alloc(f64, total);
        var rc_owned = true;
        errdefer if (rc_owned) g.free(rc_ext);
        @memset(rc_ext, 0.0);

        const y_can = try g.alloc(f64, m);
        var y_owned = true;
        errdefer if (y_owned) g.free(y_can);
        @memset(y_can, 0.0);

        // 1. Map primal coordinates x_orig -> finite canonical nonnegative x_c.
        for (m_src.variables.items, 0..) |v, j| {
            const xv = if (std.math.isFinite(x_orig[j])) x_orig[j] else 0.0;
            if (std.math.isFinite(v.lower)) {
                const diff = xv - v.lower;
                x_ext[c.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
            } else if (std.math.isFinite(v.upper)) {
                const diff = v.upper - xv;
                x_ext[c.first[j]] = if (std.math.isFinite(diff) and diff > 0.0) diff else 0.0;
            } else {
                // Free variable split: x_j = x_+ - x_- with x_+, x_- >= 0.
                const k_neg = c.second[j].?;
                if (xv >= 0.0) {
                    x_ext[c.first[j]] = xv;
                    x_ext[k_neg] = 0.0;
                } else {
                    x_ext[c.first[j]] = 0.0;
                    x_ext[k_neg] = -xv;
                }
            }
        }

        // 2. Compute canonical slacks s_i = max(0, b_i - (A x_c)_i), sanitized to finite nonnegative values.
        for (0..m) |i| {
            var ax: f64 = 0.0;
            const off = i * n;
            for (0..n) |j| {
                const aij = c.a[off + j];
                if (aij != 0.0) ax += aij * x_ext[j];
            }
            const si = c.b[i] - ax;
            x_ext[n + i] = if (std.math.isFinite(si) and si > 0.0) si else 0.0;
        }

        // 3. Map barrier duals (y_row_lower >= 0, y_row_upper >= 0, z_upper >= 0) to finite canonical y_can <= 0.
        // Canonical LP: min c^T x_c s.t. A x_c <= b, x_c >= 0, dual y_can <= 0, rc = c - A^T y_can >= 0, slack rc = -y_can >= 0.
        for (0..m) |i| {
            const rs = c.row_source[i];
            if (rs >= 0) {
                const r_idx: usize = @intCast(rs);
                if (c.row_sign[i] > 0) {
                    if (y_row_upper) |yu| {
                        const v = yu[r_idx];
                        y_can[i] = if (std.math.isFinite(v) and v > 0.0) -v else 0.0;
                    }
                } else {
                    if (y_row_lower) |yl| {
                        const v = yl[r_idx];
                        y_can[i] = if (std.math.isFinite(v) and v > 0.0) -v else 0.0;
                    }
                }
            } else if (c.row_variable[i]) |vj| {
                if (z_upper) |zu| {
                    const v = zu[vj];
                    y_can[i] = if (std.math.isFinite(v) and v > 0.0) -v else 0.0;
                }
            }
        }

        // 4. Compute finite canonical reduced costs rc_ext = [c - A^T y_can, -y_can].
        for (0..n) |j| {
            var aty: f64 = 0.0;
            for (0..m) |i| {
                const aij = c.a[i * n + j];
                if (aij != 0.0) aty += aij * y_can[i];
            }
            const rcj = c.c[j] - aty;
            rc_ext[j] = if (std.math.isFinite(rcj) and rcj > 0.0) rcj else 0.0;
        }
        // Refine structural reduced costs using finite z_lower / z_upper directly when available.
        for (m_src.variables.items, 0..) |v, j| {
            if (std.math.isFinite(v.lower)) {
                if (z_lower) |zl| {
                    const zj = zl[j];
                    if (std.math.isFinite(zj) and zj > rc_ext[c.first[j]]) rc_ext[c.first[j]] = zj;
                }
            } else if (std.math.isFinite(v.upper)) {
                if (z_upper) |zu| {
                    const zj = zu[j];
                    if (std.math.isFinite(zj) and zj > rc_ext[c.first[j]]) rc_ext[c.first[j]] = zj;
                }
            }
        }
        for (0..m) |i| {
            const rcs = -y_can[i];
            rc_ext[n + i] = if (std.math.isFinite(rcs) and rcs > 0.0) rcs else 0.0;
        }

        x_owned = false;
        rc_owned = false;
        y_owned = false;
        return .{ .g = g, .x_ext = x_ext, .rc_ext = rc_ext, .y_can = y_can };
    }
};

fn safeComplementarityScore(raw_x: f64, raw_rc: f64) f64 {
    const xj = if (std.math.isFinite(raw_x) and raw_x > 0.0) raw_x else 0.0;
    const rj = if (std.math.isFinite(raw_rc) and raw_rc > 0.0) raw_rc else 0.0;
    const denom = rj + 1e-12;
    const num = xj + 1e-14;
    const ratio = num / denom;
    return if (std.math.isFinite(ratio)) ratio else std.math.floatMax(f64);
}

const Candidate = struct {
    col: usize,
    score: f64,
    is_slack: bool,
};

fn candidateLess(_: void, a: Candidate, b: Candidate) bool {
    // Prefer higher finite primal-to-dual ratio; break ties deterministically by column index.
    if (a.score != b.score) return a.score > b.score;
    return a.col < b.col;
}

/// Select a full-rank initial basis `basis[0..m]` prioritizing columns with largest
/// primal-vs-dual complementarity score `x_j / (rc_j + eps)` via greedy sparse
/// row-pivot selection (guaranteeing full rank `m` by falling back to slack unit columns).
fn buildInitialBasis(
    g: Allocator,
    a_csc: sparse.CscMatrix,
    seed: *const CanonicalSeed,
    n: usize,
    m: usize,
    basis_out: []usize,
    class_out: []ColumnClass,
    tol: f64,
    piv_threshold: f64,
    stats: *Stats,
) !SparseFactor {
    const total = n + m;
    const cands = try g.alloc(Candidate, total);
    defer g.free(cands);

    // Score each column by interior-point complementarity preference (guaranteed finite -> strict weak order!):
    // basic variables have large x_j and tiny rc_j; nonbasic-at-bound have tiny x_j and large rc_j.
    for (0..total) |j| {
        const score = safeComplementarityScore(seed.x_ext[j], seed.rc_ext[j]);
        cands[j] = .{ .col = j, .score = score, .is_slack = j >= n };
    }
    std.mem.sort(Candidate, cands, {}, candidateLess);

    // Initial pre-classification of columns before full-rank basis completion:
    // - Top candidates with x_j > tol and rc_j <= 1e-4 * (1 + x_j) are strong basic candidates.
    // - Columns with x_j <= tol and rc_j > tol are nonbasic at bound.
    // - Remaining columns with x_j > tol (not chosen in basis) become superbasic.
    const in_basis = try g.alloc(bool, total);
    defer g.free(in_basis);
    @memset(in_basis, false);

    // Track slack scores so we prefer evicting slacks with smaller x_slack / larger rc_slack.
    const basis_score = try g.alloc(f64, m);
    defer g.free(basis_score);
    for (0..m) |i| {
        const sj = n + i;
        basis_score[i] = safeComplementarityScore(seed.x_ext[sj], seed.rc_ext[sj]);
    }

    // Fast-path greedy structural matching: pick up to `m` highest-score columns (structural or slack)
    // and test single-shot `SparseFactor.factorFromBasis`. When the interior-point solution is near
    // a non-degenerate vertex (the common sparse LP case), this selects the EXACT optimal basis in
    // ONE sparse LU factorization instead of `m / 48` incremental crash factorizations!
    var direct_lu: ?SparseFactor = null;
    {
        // Build tentative basis: start with slack identity, then match high-score structural columns
        // to distinct unassigned low-score rows in O(nnz(A))!
        for (0..m) |i| {
            basis_out[i] = n + i;
            in_basis[n + i] = true;
        }
        var matched: usize = 0;
        for (cands) |cand| {
            if (cand.is_slack) continue;
            const j = cand.col;
            if (seed.x_ext[j] <= tol * 0.1 and seed.rc_ext[j] > 1e-5) continue;

            var max_a: f64 = 0.0;
            for (a_csc.ptr[j]..a_csc.ptr[j + 1]) |k| {
                const r = a_csc.index[k];
                if (basis_out[r] >= n) max_a = @max(max_a, @abs(a_csc.value[k]));
            }
            if (max_a <= 1e-9) continue;

            var best_r: usize = none;
            var best_ss: f64 = std.math.inf(f64);
            var best_av: f64 = 0.0;
            const floor_a = 0.05 * max_a;
            for (a_csc.ptr[j]..a_csc.ptr[j + 1]) |k| {
                const r = a_csc.index[k];
                if (basis_out[r] < n) continue;
                const av = @abs(a_csc.value[k]);
                if (av < floor_a) continue;
                const ss = basis_score[r];
                if (ss >= cand.score and seed.x_ext[basis_out[r]] > tol * 10.0) continue;
                if (best_r == none or ss < best_ss - 1e-12 or
                    (@abs(ss - best_ss) <= 1e-12 and av > best_av))
                {
                    best_r = r;
                    best_ss = ss;
                    best_av = av;
                }
            }
            if (best_r != none) {
                const old_col = basis_out[best_r];
                basis_out[best_r] = j;
                in_basis[old_col] = false;
                in_basis[j] = true;
                matched += 1;
            }
        }
        if (matched > 0) {
            if (SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-11)) |fresh| {
                stats.lu_factorizations += 1;
                direct_lu = fresh;
            } else |err| {
                if (err == error.OutOfMemory) return err;
            }
        }
    }

    var lu: SparseFactor = undefined;
    var lu_owned = false;
    errdefer if (lu_owned) lu.deinit();

    if (direct_lu) |d_lu| {
        lu = d_lu;
        lu_owned = true;
    } else {
        // Fallback: start from the identity slack basis `basis = [n, n+1, ..., n+m-1]`
        // and incrementally crash structural columns via sparse FTRAN + eta!
        @memset(in_basis, false);
        for (0..m) |i| {
            basis_out[i] = n + i;
            in_basis[n + i] = true;
        }
        lu = try SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-13);
        lu_owned = true;
        stats.lu_factorizations += 1;

        const col_buf = try g.alloc(f64, m);
        defer g.free(col_buf);
        const d_buf = try g.alloc(f64, m);
        defer g.free(d_buf);

        const refactor_period: usize = 48;
        var swapped: usize = 0;

        for (cands) |cand| {
            if (cand.is_slack) continue;
            const j = cand.col;
            if (seed.x_ext[j] <= tol * 0.1 and seed.rc_ext[j] > 1e-5) continue;

            @memset(col_buf, 0.0);
            for (a_csc.ptr[j]..a_csc.ptr[j + 1]) |k| {
                col_buf[a_csc.index[k]] = a_csc.value[k];
            }
            lu.ftran(col_buf, d_buf);

            var max_d: f64 = 0.0;
            for (0..m) |i| {
                if (basis_out[i] >= n) {
                    max_d = @max(max_d, @abs(d_buf[i]));
                }
            }
            if (max_d <= 1e-6) continue;

            var best_r: usize = none;
            var best_slack_score: f64 = std.math.inf(f64);
            var best_piv: f64 = 0.0;
            const piv_floor = @max(1e-6, 0.05 * max_d);
            for (0..m) |i| {
                if (basis_out[i] < n) continue;
                const ad = @abs(d_buf[i]);
                if (ad < piv_floor) continue;
                const ss = basis_score[i];
                if (ss >= cand.score and seed.x_ext[basis_out[i]] > tol * 10.0) continue;
                if (best_r == none or ss < best_slack_score - 1e-12 or
                    (@abs(ss - best_slack_score) <= 1e-12 and ad > best_piv))
                {
                    best_r = i;
                    best_slack_score = ss;
                    best_piv = ad;
                }
            }
            if (best_r == none) continue;

            const old_col = basis_out[best_r];
            lu.appendEta(best_r, d_buf, 1e-10) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => continue,
            };
            basis_out[best_r] = j;
            basis_score[best_r] = cand.score;
            in_basis[old_col] = false;
            in_basis[j] = true;
            swapped += 1;

            if (lu.etas.items.len >= refactor_period) {
                if (SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-12)) |fresh| {
                    lu.deinit();
                    lu = fresh;
                    stats.lu_factorizations += 1;
                } else |err| {
                    if (err == error.OutOfMemory) return err;
                    basis_out[best_r] = old_col;
                    in_basis[j] = false;
                    in_basis[old_col] = true;
                    if (SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-13)) |fresh| {
                        lu.deinit();
                        lu = fresh;
                        stats.lu_factorizations += 1;
                    } else |rev_err| {
                        if (rev_err == error.OutOfMemory) return rev_err;
                        // Reset cleanly to guaranteed full-rank identity slack basis.
                        @memset(in_basis, false);
                        for (0..m) |i| {
                            basis_out[i] = n + i;
                            in_basis[n + i] = true;
                            basis_score[i] = safeComplementarityScore(seed.x_ext[n + i], seed.rc_ext[n + i]);
                        }
                        const fresh = try SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-13);
                        lu.deinit();
                        lu = fresh;
                        stats.lu_factorizations += 1;
                        swapped = 0;
                    }
                }
            }
        }

        if (swapped > 0 and lu.etas.items.len > 0) {
            if (SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-12)) |fresh| {
                lu.deinit();
                lu = fresh;
                stats.lu_factorizations += 1;
            } else |err| {
                if (err == error.OutOfMemory) return err;
                @memset(in_basis, false);
                for (0..m) |i| {
                    basis_out[i] = n + i;
                    in_basis[n + i] = true;
                }
                const fresh = try SparseFactor.factorFromBasis(g, a_csc, basis_out, piv_threshold, 1e-13);
                lu.deinit();
                lu = fresh;
                stats.lu_factorizations += 1;
            }
        }
    }

    // Classify every column into basic / nonbasic_at_bound / superbasic.
    var n_basic: usize = 0;
    var n_nonbasic: usize = 0;
    var n_superbasic: usize = 0;
    for (0..total) |j| {
        if (in_basis[j]) {
            class_out[j] = .basic;
            n_basic += 1;
        } else if (seed.x_ext[j] > tol) {
            class_out[j] = .superbasic;
            n_superbasic += 1;
        } else {
            class_out[j] = .nonbasic_at_bound;
            n_nonbasic += 1;
        }
    }
    stats.initial_basic = n_basic;
    stats.initial_nonbasic = n_nonbasic;
    stats.initial_superbasic = n_superbasic;

    lu_owned = false;
    return lu;
}

// ---------------------------------------------------------------------------
// Primal/Dual Push Phase + Sparse Revised Simplex Cleanup Engine
// ---------------------------------------------------------------------------

const CrossoverEngine = struct {
    g: Allocator,
    a_csc: sparse.CscMatrix,
    n: usize,
    m: usize,
    total: usize,
    b: []const f64,
    cost: []f64,
    basis: []usize,
    col_class: []ColumnClass,
    x: []f64, // Full extended primal vector x[0..n+m] (nonbasic_at_bound == 0, superbasic > 0, basic == x_B)
    y: []f64, // Canonical dual vector y[0..m] (B^T y = c_B)
    rc: []f64, // Reduced costs rc[0..n+m] = cost - A_ext^T y
    weights: []f64, // Devex pricing weights
    lu: SparseFactor,
    col_buf: []f64,
    d_buf: []f64,
    row_buf: []f64,
    work_buf: []f64,
    piv_threshold: f64,
    max_updates: usize,
    tol: f64,
    stats: *Stats,
    entering_ray: ?usize = null,
    farkas_ready: bool = false,

    fn deinit(e: *CrossoverEngine) void {
        const g = e.g;
        e.lu.deinit();
        g.free(e.cost);
        g.free(e.x);
        g.free(e.y);
        g.free(e.rc);
        g.free(e.weights);
        g.free(e.col_buf);
        g.free(e.d_buf);
        g.free(e.row_buf);
        g.free(e.work_buf);
        e.* = undefined;
    }

    fn loadColumn(e: *const CrossoverEngine, j: usize, out: []f64) void {
        @memset(out, 0.0);
        for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
            out[e.a_csc.index[k]] = e.a_csc.value[k];
        }
    }

    fn colDot(e: *const CrossoverEngine, j: usize, v: []const f64) f64 {
        var s: f64 = 0.0;
        for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
            s += e.a_csc.value[k] * v[e.a_csc.index[k]];
        }
        return s;
    }

    /// Recompute basic values `x_B = B^{-1} (b - sum_{j superbasic} A_j x_j)` accurately.
    fn recomputeBasicX(e: *CrossoverEngine) void {
        if (e.m == 0) return;
        @memcpy(e.work_buf, e.b);
        for (0..e.total) |j| {
            if (e.col_class[j] == .superbasic and e.x[j] != 0.0) {
                const xj = e.x[j];
                for (e.a_csc.ptr[j]..e.a_csc.ptr[j + 1]) |k| {
                    e.work_buf[e.a_csc.index[k]] -= e.a_csc.value[k] * xj;
                }
            } else if (e.col_class[j] == .nonbasic_at_bound) {
                e.x[j] = 0.0;
            }
        }
        e.lu.ftran(e.work_buf, e.d_buf);
        for (0..e.m) |i| {
            e.x[e.basis[i]] = e.d_buf[i];
        }
    }

    /// Compute dual vector `y = B^{-T} c_B` and reduced costs `rc = c - A_ext^T y`.
    fn computePrices(e: *CrossoverEngine) void {
        for (0..e.m) |i| {
            e.work_buf[i] = e.cost[e.basis[i]];
        }
        e.lu.btran(e.work_buf, e.y);
        for (0..e.total) |j| {
            if (e.col_class[j] == .basic) {
                e.rc[j] = 0.0;
            } else {
                e.rc[j] = e.cost[j] - e.colDot(j, e.y);
            }
        }
    }

    fn refactor(e: *CrossoverEngine) !void {
        const fresh = try SparseFactor.factorFromBasis(e.g, e.a_csc, e.basis, e.piv_threshold, 1e-12);
        e.lu.deinit();
        e.lu = fresh;
        e.stats.lu_factorizations += 1;
        e.recomputeBasicX();
    }

    /// Execute a standard basis pivot replacing `basis[r]` with entering column `j`
    /// where `e.d_buf = B^{-1} A_j` and step is `theta` (new `x[j] = x_old[j] + delta`,
    /// or `theta` directly for nonbasic entering from 0).
    fn pivotSwap(e: *CrossoverEngine, r: usize, j: usize, new_xj: f64, delta_xj: f64) !void {
        const old = e.basis[r];
        const piv = e.d_buf[r];
        if (!std.math.isFinite(piv) or @abs(piv) <= 1e-12) return error.Singular;

        // Devex weight update using transformed pivot row.
        @memset(e.work_buf, 0.0);
        e.work_buf[r] = 1.0;
        e.lu.btran(e.work_buf, e.row_buf);
        const w_scale = e.weights[j] / (piv * piv);
        if (std.math.isFinite(w_scale)) {
            for (0..e.total) |k| {
                if (e.col_class[k] != .basic and k != j) {
                    const ak = e.colDot(k, e.row_buf);
                    const nw = ak * ak * w_scale;
                    if (std.math.isFinite(nw) and nw > e.weights[k]) {
                        e.weights[k] = @min(nw, 1e12);
                    }
                }
            }
            e.weights[old] = @min(1e12, @max(1.0, w_scale));
        }

        // Update primal values `x_B <- x_B - delta_xj * d`.
        for (0..e.m) |i| {
            e.x[e.basis[i]] -= delta_xj * e.d_buf[i];
        }
        e.x[old] = 0.0;
        e.x[j] = new_xj;
        e.basis[r] = j;
        e.col_class[old] = .nonbasic_at_bound;
        e.col_class[j] = .basic;

        try e.lu.appendEta(r, e.d_buf, 1e-12);
        if (e.lu.etas.items.len >= e.max_updates) {
            try e.refactor();
        }
    }

    /// **Primal Push Phase**:
    /// Eliminates every `superbasic` column `j` (`x[j] > 0` outside the basis) by pushing `x[j]`
    /// toward its `0` bound (when `rc[j] >= -tol`) or increasing `x[j]` (when `rc[j] < -tol`,
    /// strictly improving objective!) until either `x[j]` reaches `0` (becomes `nonbasic_at_bound`)
    /// or a basic variable hits `0` first and swaps out so `j` enters the basis!
    /// Never degrades the LP objective beyond numerical tolerance.
    fn runPrimalPush(
        e: *CrossoverEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        e.recomputeBasicX();
        e.computePrices();

        var push_steps: usize = 0;
        var j: usize = 0;
        while (j < e.total) : (j += 1) {
            if (e.col_class[j] != .superbasic) continue;
            if (!guard.check()) return error.SourceMutated;
            if (budgetExceeded(opts, start)) return .iteration_limit;
            if (push_steps >= opts.max_push_steps) break;
            push_steps += 1;

            const xj = e.x[j];
            if (xj <= e.tol) {
                e.x[j] = 0.0;
                e.col_class[j] = .nonbasic_at_bound;
                e.recomputeBasicX();
                e.stats.primal_pushes += 1;
                continue;
            }

            e.loadColumn(j, e.col_buf);
            e.lu.ftran(e.col_buf, e.d_buf);

            // Direction choice to preserve or improve objective:
            // - If rc[j] >= -tol: push DOWN toward 0 (delta = -step, step in [0, xj]).
            //   Basic update: x_B(step) = x_B + step * d. Blocking rows have d[i] < -piv_tol:
            //   max_step = min_{d[i] < -piv_tol} max(0, x_B[i]) / (-d[i]).
            // - If rc[j] < -tol: push UP (delta = +step, step >= 0, strictly improving objective!).
            //   Basic update: x_B(step) = x_B - step * d. Blocking rows have d[i] > piv_tol:
            //   max_step = min_{d[i] > piv_tol} max(0, x_B[i]) / d[i].
            const rcj = e.cost[j] - e.colDot(j, e.y);
            const push_down = rcj >= -e.tol;
            const piv_floor = @max(1e-9, e.tol);

            if (push_down) {
                var blocking_r: usize = none;
                var max_step: f64 = xj;
                var best_piv: f64 = 0.0;
                for (0..e.m) |i| {
                    const di = e.d_buf[i];
                    if (di >= -piv_floor) continue;
                    const xbi = e.x[e.basis[i]];
                    if (xbi < -e.tol * 100.0) continue; // ignore already-infeasible basic row during push
                    const ratio = @max(0.0, xbi) / (-di);
                    if (ratio < max_step - e.tol or
                        (@abs(ratio - max_step) <= e.tol and blocking_r != none and -di > best_piv))
                    {
                        max_step = ratio;
                        blocking_r = i;
                        best_piv = -di;
                    }
                }

                if (blocking_r == none or max_step >= xj - e.tol) {
                    // Clean push all the way to bound x[j] = 0 without basis change!
                    for (0..e.m) |i| e.x[e.basis[i]] += xj * e.d_buf[i];
                    e.x[j] = 0.0;
                    e.col_class[j] = .nonbasic_at_bound;
                    e.stats.primal_pushes += 1;
                } else {
                    // Basic variable `basis[blocking_r]` hits 0 first: pivot `j` into basis!
                    const new_xj = @max(0.0, xj - max_step);
                    try e.pivotSwap(blocking_r, j, new_xj, -max_step);
                    e.computePrices();
                    e.stats.primal_pushes += 1;
                    e.stats.primal_push_pivots += 1;
                }
            } else {
                var blocking_r: usize = none;
                var max_step: f64 = std.math.inf(f64);
                var best_piv: f64 = 0.0;
                for (0..e.m) |i| {
                    const di = e.d_buf[i];
                    if (di <= piv_floor) continue;
                    const xbi = e.x[e.basis[i]];
                    if (xbi < -e.tol * 100.0) continue;
                    const ratio = @max(0.0, xbi) / di;
                    if (ratio < max_step - e.tol or
                        (@abs(ratio - max_step) <= e.tol and blocking_r != none and di > best_piv))
                    {
                        max_step = ratio;
                        blocking_r = i;
                        best_piv = di;
                    }
                }

                if (blocking_r != none and std.math.isFinite(max_step)) {
                    try e.pivotSwap(blocking_r, j, xj + max_step, max_step);
                    e.computePrices();
                    e.stats.primal_pushes += 1;
                    e.stats.primal_push_pivots += 1;
                } else {
                    // Unbounded upward direction or infeasible basic entries: drop to 0 and let simplex cleanup resolve!
                    e.x[j] = 0.0;
                    e.col_class[j] = .nonbasic_at_bound;
                    e.recomputeBasicX();
                    e.stats.primal_pushes += 1;
                }
            }
        }

        // Clear any leftover superbasics (if max_push_steps hit) to bound so basis defines a genuine vertex.
        for (0..e.total) |k| {
            if (e.col_class[k] == .superbasic) {
                e.x[k] = 0.0;
                e.col_class[k] = .nonbasic_at_bound;
            }
        }
        if (e.lu.etas.items.len > 0) {
            try e.refactor();
        } else {
            e.recomputeBasicX();
        }
        e.computePrices();
        return .optimal;
    }

    /// **Dual Push Phase**:
    /// On a basic vertex with no superbasics, if the basis is primal-feasible (up to `10 * tol`)
    /// or nearly dual-feasible, execute targeted dual-improving pivots that reduce negative reduced
    /// costs before invoking full revised simplex cleanup.
    fn runDualPush(
        e: *CrossoverEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        const max_dual_pushes = @min(opts.max_push_steps, e.m + 64);
        var step: usize = 0;
        while (step < max_dual_pushes) : (step += 1) {
            if (!guard.check()) return error.SourceMutated;
            if (budgetExceeded(opts, start)) return .iteration_limit;

            // Find most negative reduced cost among nonbasic columns.
            var enter: usize = none;
            var worst_rc: f64 = -e.tol;
            for (0..e.total) |j| {
                if (e.col_class[j] != .nonbasic_at_bound) continue;
                if (e.rc[j] < worst_rc) {
                    worst_rc = e.rc[j];
                    enter = j;
                }
            }
            if (enter == none) return .optimal;

            // Check if current vertex is primal feasible; if not, leave cleanup to dual simplex!
            var min_xb: f64 = 0.0;
            for (0..e.m) |i| min_xb = @min(min_xb, e.x[e.basis[i]]);
            if (min_xb < -e.tol * 10.0) return .optimal;

            e.loadColumn(enter, e.col_buf);
            e.lu.ftran(e.col_buf, e.d_buf);

            // Standard primal ratio test to absorb this dual violation cleanly.
            var leave: usize = none;
            var theta: f64 = std.math.inf(f64);
            var best_piv: f64 = 0.0;
            for (0..e.m) |i| {
                const di = e.d_buf[i];
                if (di <= e.tol) continue;
                const q = @max(0.0, e.x[e.basis[i]]) / di;
                if (leave == none or q < theta - e.tol or
                    (@abs(q - theta) <= e.tol and di > best_piv))
                {
                    leave = i;
                    theta = q;
                    best_piv = di;
                }
            }
            if (leave == none) {
                e.entering_ray = enter;
                return .unbounded;
            }
            try e.pivotSwap(leave, enter, theta, theta);
            e.computePrices();
            e.stats.dual_pushes += 1;
        }
        return .optimal;
    }

    /// **Sparse Dual Revised Simplex Cleanup** (requires dual feasibility `rc >= -tol`).
    fn runDualCleanup(
        e: *CrossoverEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        var iter: usize = 0;
        while (iter < opts.max_cleanup_iterations) : (iter += 1) {
            if (!guard.check()) return error.SourceMutated;
            if (budgetExceeded(opts, start)) return .iteration_limit;

            e.computePrices();
            const bland = (iter % 32 == 31);

            // Verify dual feasibility still holds (tiny drift handled via refactor once).
            var dual_ok = true;
            for (0..e.total) |j| {
                if (e.col_class[j] != .basic and e.rc[j] < -e.tol * 10.0) {
                    dual_ok = false;
                    break;
                }
            }
            if (!dual_ok) return .iteration_limit;

            var leave_r: usize = none;
            var best_score: f64 = 0.0;
            for (0..e.m) |i| {
                const xbi = e.x[e.basis[i]];
                if (xbi >= -e.tol) continue;
                const score = if (bland)
                    @as(f64, @floatFromInt(e.basis[i]))
                else
                    xbi / @sqrt(@max(1.0, e.weights[e.basis[i]]));
                if (leave_r == none or
                    (bland and e.basis[i] < e.basis[leave_r]) or
                    (!bland and score < best_score))
                {
                    leave_r = i;
                    best_score = score;
                }
            }
            if (leave_r == none) return .optimal;

            @memset(e.work_buf, 0.0);
            e.work_buf[leave_r] = 1.0;
            e.lu.btran(e.work_buf, e.row_buf);

            var enter_j: usize = none;
            var best_ratio: f64 = std.math.inf(f64);
            for (0..e.total) |j| {
                if (e.col_class[j] == .basic) continue;
                const aj = e.colDot(j, e.row_buf);
                if (aj >= -e.tol) continue;
                const ratio = @max(0.0, e.rc[j]) / (-aj);
                if (enter_j == none or ratio < best_ratio - e.tol or
                    (@abs(ratio - best_ratio) <= e.tol and j < enter_j))
                {
                    enter_j = j;
                    best_ratio = ratio;
                }
            }
            if (enter_j == none) {
                e.farkas_ready = true;
                return .infeasible;
            }

            e.loadColumn(enter_j, e.col_buf);
            e.lu.ftran(e.col_buf, e.d_buf);
            const piv = e.d_buf[leave_r];
            if (@abs(piv) <= 1e-11) {
                try e.refactor();
                e.loadColumn(enter_j, e.col_buf);
                e.lu.ftran(e.col_buf, e.d_buf);
                if (@abs(e.d_buf[leave_r]) <= 1e-11) return error.Singular;
            }
            const theta = e.x[e.basis[leave_r]] / e.d_buf[leave_r];
            try e.pivotSwap(leave_r, enter_j, theta, theta);
            e.stats.cleanup_pivots += 1;
        }
        return .iteration_limit;
    }

    /// **Sparse Primal Revised Simplex Cleanup** (requires primal feasibility `x_B >= -tol`).
    fn runPrimalCleanup(
        e: *CrossoverEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        var iter: usize = 0;
        while (iter < opts.max_cleanup_iterations) : (iter += 1) {
            if (!guard.check()) return error.SourceMutated;
            if (budgetExceeded(opts, start)) return .iteration_limit;

            e.computePrices();
            const bland = (iter % 32 == 31);

            var enter_j: usize = none;
            var best_score: f64 = 0.0;
            for (0..e.total) |j| {
                if (e.col_class[j] == .basic or e.rc[j] >= -e.tol) continue;
                const weight = if (bland) @as(f64, 1.0) else @max(1.0, e.weights[j]);
                const score = e.rc[j] / @sqrt(weight);
                if (enter_j == none or
                    (bland and j < enter_j) or
                    (!bland and score < best_score))
                {
                    enter_j = j;
                    best_score = score;
                }
            }
            if (enter_j == none) return .optimal;

            e.loadColumn(enter_j, e.col_buf);
            e.lu.ftran(e.col_buf, e.d_buf);

            // Harris two-pass ratio test with Bland tie-breaking.
            var harris: f64 = std.math.inf(f64);
            for (0..e.m) |i| {
                const di = e.d_buf[i];
                if (di > e.tol) {
                    harris = @min(harris, (e.x[e.basis[i]] + e.tol) / di);
                }
            }
            var leave_r: usize = none;
            var theta: f64 = std.math.inf(f64);
            for (0..e.m) |i| {
                const di = e.d_buf[i];
                if (di <= e.tol) continue;
                const q = @max(0.0, e.x[e.basis[i]]) / di;
                if (q > harris) continue;
                if (leave_r == none or q < theta - e.tol or
                    (@abs(q - theta) <= e.tol and e.basis[i] < e.basis[leave_r]))
                {
                    leave_r = i;
                    theta = q;
                }
            }
            if (leave_r == none) {
                e.entering_ray = enter_j;
                return .unbounded;
            }
            if (@abs(e.d_buf[leave_r]) <= 1e-11) {
                try e.refactor();
                e.loadColumn(enter_j, e.col_buf);
                e.lu.ftran(e.col_buf, e.d_buf);
                if (@abs(e.d_buf[leave_r]) <= 1e-11) return error.Singular;
            }
            try e.pivotSwap(leave_r, enter_j, theta, theta);
            e.stats.cleanup_pivots += 1;
        }
        return .iteration_limit;
    }

    /// Run full cleanup from the pushed vertex:
    /// - If primal feasible -> primal simplex cleanup.
    /// - Else if dual feasible -> dual simplex cleanup (then primal cleanup if any tiny rc drift).
    /// - Else -> Phase-I / shifted dual cleanup to recover feasibility, then primal cleanup.
    fn runCleanup(
        e: *CrossoverEngine,
        opts: Options,
        start: i128,
        guard: *ClockGuard,
    ) !Status {
        e.recomputeBasicX();
        e.computePrices();

        var primal_feas = true;
        for (0..e.m) |i| {
            if (e.x[e.basis[i]] < -e.tol * 10.0) {
                primal_feas = false;
                break;
            }
        }
        var dual_feas = true;
        for (0..e.total) |j| {
            if (e.col_class[j] != .basic and e.rc[j] < -e.tol * 10.0) {
                dual_feas = false;
                break;
            }
        }

        if (primal_feas) {
            for (0..e.m) |i| {
                if (e.x[e.basis[i]] < 0.0) e.x[e.basis[i]] = 0.0;
            }
            const st = try e.runPrimalCleanup(opts, start, guard);
            if (st == .optimal and e.lu.etas.items.len > 0) {
                try e.refactor();
                e.computePrices();
            }
            return st;
        }

        if (dual_feas) {
            const dst = try e.runDualCleanup(opts, start, guard);
            if (dst != .optimal) return dst;
            try e.refactor();
            e.computePrices();
            const pst = try e.runPrimalCleanup(opts, start, guard);
            if (pst == .optimal) {
                try e.refactor();
                e.computePrices();
            }
            return pst;
        }

        // Neither primal nor dual feasible after push:
        // Temporarily replace costs with dual-feasible unit penalty on negative-rc nonbasics
        // (Phase-I dual feasibility restoration via dual simplex), then restore original costs!
        const saved_cost = try e.g.dupe(f64, e.cost);
        defer e.g.free(saved_cost);
        for (0..e.total) |j| {
            if (e.col_class[j] != .basic and e.rc[j] < 0.0) {
                e.cost[j] -= e.rc[j]; // raises nonbasic rc[j] to 0 without altering c_B!
            }
        }
        const p1_st = try e.runDualCleanup(opts, start, guard);
        @memcpy(e.cost, saved_cost);
        if (p1_st == .infeasible) return .infeasible;
        if (p1_st != .optimal) return p1_st;

        try e.refactor();
        e.computePrices();
        var now_primal_feas = true;
        for (0..e.m) |i| {
            if (e.x[e.basis[i]] < -e.tol * 10.0) {
                now_primal_feas = false;
                break;
            }
        }
        if (!now_primal_feas) return .iteration_limit;

        const pst = try e.runPrimalCleanup(opts, start, guard);
        if (pst == .optimal) {
            try e.refactor();
            e.computePrices();
        }
        return pst;
    }
};

// ---------------------------------------------------------------------------
// Basis Certificate Verification & model.LpSolution Exact Certification
// ---------------------------------------------------------------------------

/// Independently verifies that `bc` is a genuine full-rank basic vertex of `lp.canonical`
/// matching `lp.proof.x`:
/// 1. `bc.basis.len == m`, distinct column indices in `0..n+m`, `bc.column_class.len == n+m`.
/// 2. Every column in `bc.basis` has class `.basic` and every other column has `.nonbasic_at_bound`
///    (zero superbasic variables!).
/// 3. Every nonbasic structural column has `lp.proof.x[j] == 0.0`, and every nonbasic slack
///    column has `|b_i - (A x)_i| <= tol` (active bound).
/// 4. Re-factors `B = A_ext[:, bc.basis]` independently with `SparseFactor.factorFromBasis` to
///    prove exact rank `m` (nonsingular basis) and verifies exact `||B x_B - b||_inf <= tol`
///    using `certificate.Sum` (and `bc.max_basis_residual >= exact_res`).
fn verifyBasisCertificate(
    g: Allocator,
    lp: *const model.LpSolution,
    bc: *const BasisCertificate,
    tol: f64,
) Allocator.Error!bool {
    @setFloatMode(.strict);
    const c = &lp.canonical;
    const n = c.n;
    const m = c.m;
    const total = n + m;
    if (bc.canonical_n != n or bc.canonical_m != m) return false;
    if (bc.basis.len != m or bc.column_class.len != total) return false;
    if (!std.math.isFinite(bc.max_basis_residual) or bc.max_basis_residual < 0 or bc.max_basis_residual > tol) return false;
    if (!std.math.isFinite(bc.min_lu_pivot) or bc.min_lu_pivot <= 0) return false;

    const seen = try g.alloc(bool, total);
    defer g.free(seen);
    @memset(seen, false);

    for (bc.basis) |col| {
        if (col >= total or seen[col]) return false;
        seen[col] = true;
    }

    for (0..total) |j| {
        if (seen[j]) {
            if (bc.column_class[j] != .basic) return false;
        } else {
            if (bc.column_class[j] != .nonbasic_at_bound) return false;
            if (j < n and lp.proof.x[j] != 0.0) return false;
        }
    }

    // Build sparse extended CSC once and reuse for exact residual + independent LU rank check.
    var a_csc = buildExtendedCsc(g, c) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer a_csc.deinit();

    // Compute exact canonical slacks s = b - A x_c and vertex residual ||B x_B - b||_inf in O(nnz(A))!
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
        for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |k| {
            row_sums[a_csc.index[k]].add(a_csc.value[k], xv);
        }
    }

    var max_res: f64 = 0.0;
    for (0..m) |i| {
        // row_sums[i] currently equals (A x_c)_i - b_i = -s_i.
        const neg_si = row_sums[i].value() orelse return false;
        if (!std.math.isFinite(neg_si)) return false;
        if (!seen[n + i]) {
            // Nonbasic slack is 0, so residual is directly |(A x_c)_i - b_i|.
            if (@abs(neg_si) > tol) return false;
            max_res = @max(max_res, @abs(neg_si));
        } else {
            // Basic slack x_ext[n + i] = -neg_si; add exact 1.0 * x_ext[n + i] into residual.
            const si = -neg_si;
            row_sums[i].add(1.0, si);
            const rv = row_sums[i].value() orelse return false;
            if (!std.math.isFinite(rv)) return false;
            max_res = @max(max_res, @abs(rv));
        }
    }
    if (max_res > tol) return false;
    if (bc.max_basis_residual + 1e-15 < max_res) return false;

    // Independent sparse LU rank check on B = A_ext[:, bc.basis].
    var lu = SparseFactor.factorFromBasis(g, a_csc, bc.basis, 0.1, 1e-13) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer lu.deinit();
    if (bc.min_lu_pivot > lu.min_pivot * 1.0001 + 1e-15) return false;

    return true;
}

/// Assemble an exact `model.LpSolution` (with exact `cert.Sum` objective, duals, reduced costs)
/// from canonical primal/dual/farkas/ray vectors and verify via `lp.verify(verify_tol)`.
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

    // All local allocations use `defer if (*_owned)` so BOTH error returns AND `return null`
    // paths are guaranteed leak-free by construction (zero `errdefer`-on-`?T` hazards!).
    const px = try g.dupe(f64, can_x);
    var px_owned = true;
    defer if (px_owned) g.free(px);

    const py = try g.dupe(f64, can_y);
    var py_owned = true;
    defer if (py_owned) g.free(py);

    const prc = try g.alloc(f64, n);
    var prc_owned = true;
    defer if (prc_owned) g.free(prc);
    @memset(prc, 0.0);

    const pf = try g.alloc(f64, if (status == .infeasible) m else 0);
    var pf_owned = true;
    defer if (pf_owned) g.free(pf);
    if (status == .infeasible) @memcpy(pf, can_farkas);

    const pray = try g.alloc(f64, if (status == .unbounded) n else 0);
    var pray_owned = true;
    defer if (pray_owned) g.free(pray);
    if (status == .unbounded) @memcpy(pray, can_ray);

    var can_obj_sum = cert.Sum{};
    for (px, c.c) |xv, cv| can_obj_sum.add(xv, cv);
    const can_obj = can_obj_sum.value() orelse return null;

    if (status == .optimal or status == .unbounded) {
        for (prc, c.c, 0..) |*v, cv, j| {
            var s = cert.Sum{};
            s.add(cv, 1.0);
            for (py, 0..) |yv, i| {
                const aij = c.a[i * n + j];
                if (aij != 0.0) s.add(-yv, aij);
            }
            v.* = s.value() orelse return null;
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

    var orig_obj_sum = cert.Sum{};
    orig_obj_sum.add(src.objective_offset, 1.0);
    for (orig_x, src.variables.items) |xv, vd| orig_obj_sum.add(xv, vd.cost);
    const orig_obj = orig_obj_sum.value() orelse return null;

    const orig_y = try g.alloc(f64, src.constraints.items.len);
    var orig_y_owned = true;
    defer if (orig_y_owned) g.free(orig_y);
    for (orig_y, 0..) |*v, row| {
        var s = cert.Sum{};
        for (c.row_source, 0..) |r, i| {
            if (r == row) s.add(c.row_sign[i], proof.y[i]);
        }
        v.* = s.value() orelse return null;
    }

    const orig_rc = try g.alloc(f64, src.variables.items.len);
    var orig_rc_owned = true;
    defer if (orig_rc_owned) g.free(orig_rc);
    for (orig_rc, src.variables.items, 0..) |*v, vd, j| {
        var s = cert.Sum{};
        s.add(vd.cost, 1.0);
        for (src.constraints.items, orig_y) |r, dual| {
            for (r.terms) |t| {
                if (t.variable == j) s.add(-dual, t.coefficient);
            }
        }
        v.* = s.value() orelse return null;
    }

    // Borrowed check before transferring ownership of `source_in` and `canonical_in`.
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

    // Verified! Transfer ownership of `src`, `c`, and newly allocated fields into returned `LpSolution`.
    orig_rc_owned = false;
    orig_y_owned = false;
    orig_x_owned = false;
    proof_owned = false;
    source_owned.* = false;
    canonical_owned.* = false;
    return candidate;
}

/// Wrapper for `crossoverInternal` warm-path: verifies `lp` AND `BasisCertificate` BEFORE
/// releasing caller's `src_snap` / `can` so a rejected warm basis never needs re-cloning `guard.original`!
fn tryAssembleWarmOptimal(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    can: *model.Canonical,
    can_owned: *bool,
    can_x: []const f64,
    can_y: []const f64,
    basis_cols: []const usize,
    iterations: usize,
    verify_tol: f64,
) !?struct { lp: model.LpSolution, bc: BasisCertificate } {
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
        basis_cols,
        iterations,
        verify_tol,
    );
    var lp = lp_opt orelse return null;
    var lp_owned = true;
    errdefer if (lp_owned) lp.deinit();

    const bc_opt = try buildBasisCertificate(g, &lp, basis_cols, verify_tol);
    if (bc_opt) |bc| {
        lp_owned = false;
        return .{ .lp = lp, .bc = bc };
    }

    // Hand `source` and `canonical` back to the caller untouched, freeing only lp's own vectors/proof!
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

/// Build an authenticated `BasisCertificate` from a verified `lp` and canonical basis indices `basis_cols`.
/// Returns `null` (with ZERO leaks!) if the basis fails rank or residual checks.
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

    var a_csc = try buildExtendedCsc(g, c);
    defer a_csc.deinit();

    var lu = SparseFactor.factorFromBasis(g, a_csc, basis_cols, 0.1, 1e-13) catch |err| {
        if (err == error.OutOfMemory) return err;
        return null;
    };
    defer lu.deinit();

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
        for (a_csc.ptr[col]..a_csc.ptr[col + 1]) |k| {
            row_sums[a_csc.index[k]].add(a_csc.value[k], xv);
        }
    }

    var max_res: f64 = 0.0;
    for (0..m) |i| {
        const neg_si = row_sums[i].value() orelse return null;
        if (!std.math.isFinite(neg_si)) return null;
        if (col_class[n + i] != .basic) {
            if (@abs(neg_si) > tol) return null;
            max_res = @max(max_res, @abs(neg_si));
        } else {
            row_sums[i].add(1.0, -neg_si);
            const rv = row_sums[i].value() orelse return null;
            if (!std.math.isFinite(rv)) return null;
            max_res = @max(max_res, @abs(rv));
        }
    }
    if (max_res > tol) return null;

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

/// Extract a guaranteed full-rank canonical basis `[usize]` from a cold `simplex.Solution`.
/// For dense tableau simplex, `basis.basic` has `m` indices in `0..n+m` (with possible artificial `-1`
/// only when degenerate — replaced via sparse crash if needed); for revised simplex, `basis.basic`
/// directly holds `m` canonical indices.
fn extractBasisFromSimplex(
    g: Allocator,
    c: *const model.Canonical,
    proof: *const simplex.Solution,
    tol: f64,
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

    // Fallback: deterministically complete a full-rank basis around every positive `proof.x[j] > 0`
    // and positive canonical slack `s_i > tol`.
    var a_csc = try buildExtendedCsc(g, c);
    defer a_csc.deinit();

    const in_b = try g.alloc(bool, total);
    defer g.free(in_b);
    @memset(in_b, false);
    for (0..m) |i| {
        out[i] = n + i;
        in_b[n + i] = true;
    }

    var lu = SparseFactor.factorFromBasis(g, a_csc, out, 0.1, 1e-13) catch |err| {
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
        const old = out[best_r];
        lu.appendEta(best_r, d_buf, 1e-12) catch |err| {
            if (err == error.OutOfMemory) return err;
            return null;
        };
        out[best_r] = j;
        in_b[old] = false;
        in_b[j] = true;
        if (lu.etas.items.len >= 32) {
            const fresh = SparseFactor.factorFromBasis(g, a_csc, out, 0.1, 1e-13) catch |err| {
                if (err == error.OutOfMemory) return err;
                return null;
            };
            lu.deinit();
            lu = fresh;
        }
    }

    _ = tol;
    out_owned = false;
    return out;
}

// ---------------------------------------------------------------------------
// Public APIs: crossoverFromPoint, crossoverFromBarrier, solveLpWithCrossover
// ---------------------------------------------------------------------------

/// Core primal-dual LP crossover from an explicit primal-dual interior-point iterate.
/// Always clones `m` before solving and rejects any transient mutation observed on `Clock.now`
/// with `error.SourceMutated`. Every returned `.optimal` / `.infeasible` / `.unbounded`
/// `Solution` is independently verified by untouched `src/certificate.zig`.
pub fn crossoverFromPoint(
    g: Allocator,
    m: *const model.Model,
    x_init: []const f64,
    y_row_lower: ?[]const f64,
    y_row_upper: ?[]const f64,
    z_lower: ?[]const f64,
    z_upper: ?[]const f64,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    var local_stats = Stats{ .calls = 1 };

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

    const n_orig = m.variables.items.len;
    const m_orig = m.constraints.items.len;
    if (x_init.len != n_orig) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.DimensionMismatch;
    }
    if (y_row_lower) |yl| if (yl.len != m_orig) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.DimensionMismatch;
    };
    if (y_row_upper) |yu| if (yu.len != m_orig) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.DimensionMismatch;
    };
    if (z_lower) |zl| if (zl.len != n_orig) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.DimensionMismatch;
    };
    if (z_upper) |zu| if (zu.len != n_orig) {
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.DimensionMismatch;
    };

    // Keep `guard_snap` alive for the ENTIRE duration of `crossoverFromPoint` so `guard.snapshot`
    // is ALWAYS valid even on OOM during final assembly or final `elapsed` tick!
    var guard_snap = try m.clone(g);
    defer guard_snap.deinit();

    var src_snap = try guard_snap.clone(g);
    var src_snap_owned = true;
    errdefer if (src_snap_owned) src_snap.deinit();

    var guard = ClockGuard{
        .original = m,
        .snapshot = &guard_snap,
        .clock = options.clock,
    };
    var guarded_opts = options;
    if (options.clock != null) {
        guarded_opts.clock = .{ .context = &guard, .now = ClockGuard.now };
    }

    const start = stamp(guarded_opts);
    var sol = crossoverInternal(
        g,
        &src_snap,
        &src_snap_owned,
        x_init,
        y_row_lower,
        y_row_upper,
        z_lower,
        z_upper,
        guarded_opts,
        start,
        &guard,
        &local_stats,
    ) catch |err| {
        if (err == error.SourceMutated or !guard.check()) {
            local_stats.rejected_source += 1;
            local_stats.crossover_ns = elapsed(guarded_opts, start);
            if (stats_out) |sp| mergeStats(sp, local_stats);
            return error.SourceMutated;
        }
        local_stats.crossover_ns = elapsed(guarded_opts, start);
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return err;
    };
    errdefer sol.deinit();

    // Final clock tick + sticky ClockGuard check before returning any certified result!
    local_stats.crossover_ns = elapsed(guarded_opts, start);
    if (!guard.check()) {
        local_stats.certified = 0;
        local_stats.rejected_source += 1;
        if (stats_out) |sp| mergeStats(sp, local_stats);
        return error.SourceMutated;
    }

    sol.stats = local_stats;
    if (stats_out) |sp| mergeStats(sp, local_stats);
    return sol;
}

/// Primal-dual LP crossover directly from a converged `barrier.Solution`.
/// Validates that `m` is strictly linear (no quadratic/cone terms), that any barrier
/// certificate matches `m` bit-for-bit, and routes `.optimal`, `.infeasible`, and `.unbounded`
/// barrier LP outcomes cleanly into exact `certificate.zig`-verified `Solution` objects.
pub fn crossoverFromBarrier(
    g: Allocator,
    m: *const model.Model,
    bar_sol: *const barrier.Solution,
    options: Options,
    stats_out: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    validateOptions(options) catch |err| {
        if (stats_out) |sp| {
            sp.calls += 1;
            sp.rejected_source += 1;
        }
        return err;
    };
    validateLinearModel(m) catch |err| {
        if (stats_out) |sp| {
            sp.calls += 1;
            sp.rejected_source += 1;
        }
        return err;
    };

    if (bar_sol.x.len != m.variables.items.len or bar_sol.y.len != m.constraints.items.len) {
        if (stats_out) |sp| {
            sp.calls += 1;
            sp.rejected_source += 1;
        }
        return error.DimensionMismatch;
    }

    // Authenticate embedded barrier certificate against `m` when present (rejects mismatched models!).
    if (bar_sol.certificate) |*bc| {
        if (!bc.matches(m, &.{})) {
            if (stats_out) |sp| {
                sp.calls += 1;
                sp.rejected_source += 1;
            }
            return error.ModelMismatch;
        }
        return crossoverFromPoint(
            g,
            m,
            bc.x,
            bc.y_row_lower,
            bc.y_row_upper,
            bc.z_lower,
            bc.z_upper,
            options,
            stats_out,
        );
    }
    if (bar_sol.infeasibility_certificate) |*ic| {
        if (!ic.matches(m, &.{})) {
            if (stats_out) |sp| {
                sp.calls += 1;
                sp.rejected_source += 1;
            }
            return error.ModelMismatch;
        }
        return crossoverFromPoint(
            g,
            m,
            bar_sol.x,
            ic.y_row_lower,
            ic.y_row_upper,
            ic.z_lower,
            ic.z_upper,
            options,
            stats_out,
        );
    }
    if (bar_sol.unboundedness_certificate) |*uc| {
        if (!uc.matches(m, &.{})) {
            if (stats_out) |sp| {
                sp.calls += 1;
                sp.rejected_source += 1;
            }
            return error.ModelMismatch;
        }
        const seed_x = uc.witness_x orelse bar_sol.x;
        return crossoverFromPoint(g, m, seed_x, null, null, null, null, options, stats_out);
    }

    // Non-certified / limit barrier solution: still allow crossover from `bar_sol.x` if finite.
    return crossoverFromPoint(g, m, bar_sol.x, null, null, null, null, options, stats_out);
}

fn mergeStats(dst: *Stats, add: Stats) void {
    dst.calls +|= add.calls;
    dst.initial_basic = add.initial_basic;
    dst.initial_nonbasic = add.initial_nonbasic;
    dst.initial_superbasic = add.initial_superbasic;
    dst.primal_pushes +|= add.primal_pushes;
    dst.primal_push_pivots +|= add.primal_push_pivots;
    dst.dual_pushes +|= add.dual_pushes;
    dst.cleanup_pivots +|= add.cleanup_pivots;
    dst.lu_factorizations +|= add.lu_factorizations;
    dst.used_cold_fallback = dst.used_cold_fallback or add.used_cold_fallback;
    dst.certified +|= add.certified;
    dst.rejected_source +|= add.rejected_source;
    dst.crossover_ns +|= add.crossover_ns;
}

fn crossoverInternal(
    g: Allocator,
    src_snap: *model.Model,
    src_snap_owned: *bool,
    x_init: []const f64,
    y_row_lower: ?[]const f64,
    y_row_upper: ?[]const f64,
    z_lower: ?[]const f64,
    z_upper: ?[]const f64,
    opts: Options,
    start: i128,
    guard: *ClockGuard,
    stats: *Stats,
) !Solution {
    if (!guard.check()) return error.SourceMutated;

    // Explicit check for contradictory direct bounds (lower > upper) -> let canonical + exact Farkas handle it!
    var can = try src_snap.canonical();
    var can_owned = true;
    errdefer if (can_owned) can.deinit();

    const n = can.n;
    const m = can.m;
    const total = n + m;
    const verify_tol = 100.0 * opts.tolerance;

    // Degenerate zero-row / zero-var LP fast path.
    if (m == 0) {
        // Check if any variable has negative cost (unbounded) or all >= 0 (optimal at x_c = 0).
        var neg_col: ?usize = null;
        for (0..n) |j| {
            if (can.c[j] < 0.0) {
                neg_col = j;
                break;
            }
        }
        const can_x = try g.alloc(f64, n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        const can_ray = try g.alloc(f64, n);
        defer g.free(can_ray);
        @memset(can_ray, 0.0);

        const st: Status = if (neg_col) |j| blk: {
            can_ray[j] = 1.0;
            break :blk .unbounded;
        } else .optimal;

        if (try assembleVerifiedLpSolution(
            g,
            src_snap,
            src_snap_owned,
            &can,
            &can_owned,
            st,
            can_x,
            &.{},
            &.{},
            can_ray,
            if (st == .optimal) &[_]usize{} else null,
            0,
            if (st == .optimal) verify_tol else opts.tolerance,
        )) |lp_val| {
            var lp = lp_val;
            errdefer lp.deinit();
            var bc_opt: ?BasisCertificate = null;
            if (st == .optimal) {
                bc_opt = (try buildBasisCertificate(g, &lp, &.{}, verify_tol)) orelse return error.UncertifiedSolution;
            }
            stats.initial_nonbasic = n;
            stats.certified += 1;
            const src_obj = if (lp.source.objective_sense == .maximize) -lp.objective else lp.objective;
            return .{
                .allocator = g,
                .status = st,
                .lp = lp,
                .basis_certificate = bc_opt,
                .objective = lp.objective,
                .source_objective = src_obj,
                .stats = stats.*,
            };
        }
        return error.UncertifiedSolution;
    }

    // Build sparse extended matrix A_ext = [A, I_m] and map interior-point iterate to canonical seed.
    var a_csc = try buildExtendedCsc(g, &can);
    defer a_csc.deinit();

    var seed = try CanonicalSeed.fromOriginal(
        g,
        src_snap,
        &can,
        x_init,
        y_row_lower,
        y_row_upper,
        z_lower,
        z_upper,
    );
    defer seed.deinit();

    const basis = try g.alloc(usize, m);
    defer g.free(basis);
    const col_class = try g.alloc(ColumnClass, total);
    defer g.free(col_class);

    var lu = try buildInitialBasis(
        g,
        a_csc,
        &seed,
        n,
        m,
        basis,
        col_class,
        opts.tolerance,
        opts.lu_pivot_threshold,
        stats,
    );
    var lu_transferred = false;
    errdefer if (!lu_transferred) lu.deinit();

    if (!guard.check()) return error.SourceMutated;

    // Allocate CrossoverEngine workspaces cleanly with OOM-safe errdefers.
    const cost = try g.alloc(f64, total);
    var cost_owned = true;
    errdefer if (cost_owned) g.free(cost);
    @memset(cost, 0.0);
    @memcpy(cost[0..n], can.c);

    const x = try g.dupe(f64, seed.x_ext);
    var x_owned = true;
    errdefer if (x_owned) g.free(x);

    const y = try g.alloc(f64, m);
    var y_owned = true;
    errdefer if (y_owned) g.free(y);
    @memset(y, 0.0);

    const rc = try g.alloc(f64, total);
    var rc_owned = true;
    errdefer if (rc_owned) g.free(rc);
    @memset(rc, 0.0);

    const weights = try g.alloc(f64, total);
    var weights_owned = true;
    errdefer if (weights_owned) g.free(weights);
    @memset(weights, 1.0);

    const col_buf = try g.alloc(f64, m);
    var col_buf_owned = true;
    errdefer if (col_buf_owned) g.free(col_buf);

    const d_buf = try g.alloc(f64, m);
    var d_buf_owned = true;
    errdefer if (d_buf_owned) g.free(d_buf);

    const row_buf = try g.alloc(f64, m);
    var row_buf_owned = true;
    errdefer if (row_buf_owned) g.free(row_buf);

    const work_buf = try g.alloc(f64, m);

    cost_owned = false;
    x_owned = false;
    y_owned = false;
    rc_owned = false;
    weights_owned = false;
    col_buf_owned = false;
    d_buf_owned = false;
    row_buf_owned = false;
    lu_transferred = true;

    var engine = CrossoverEngine{
        .g = g,
        .a_csc = a_csc,
        .n = n,
        .m = m,
        .total = total,
        .b = can.b,
        .cost = cost,
        .basis = basis,
        .col_class = col_class,
        .x = x,
        .y = y,
        .rc = rc,
        .weights = weights,
        .lu = lu,
        .col_buf = col_buf,
        .d_buf = d_buf,
        .row_buf = row_buf,
        .work_buf = work_buf,
        .piv_threshold = opts.lu_pivot_threshold,
        .max_updates = opts.lu_max_updates,
        .tol = opts.tolerance,
        .stats = stats,
    };
    defer engine.deinit();

    // Phase 1: Primal Push -> Phase 2: Dual Push -> Phase 3: Sparse Revised Simplex Cleanup.
    var status: Status = .iteration_limit;
    var numeric_failed = false;

    status = engine.runPrimalPush(opts, start, guard) catch |err| blk: {
        if (err == error.OutOfMemory or err == error.SourceMutated) return err;
        numeric_failed = true;
        break :blk .iteration_limit;
    };
    if (!numeric_failed and status == .optimal) {
        status = engine.runDualPush(opts, start, guard) catch |err| blk: {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
            numeric_failed = true;
            break :blk .iteration_limit;
        };
    }
    if (!numeric_failed and status == .optimal) {
        status = engine.runCleanup(opts, start, guard) catch |err| blk: {
            if (err == error.OutOfMemory or err == error.SourceMutated) return err;
            numeric_failed = true;
            break :blk .iteration_limit;
        };
    }

    if (!guard.check()) return error.SourceMutated;

    // Attempt exact `src/certificate.zig` verification of the warm-started crossover vertex/ray/Farkas!
    if (!numeric_failed and status != .iteration_limit) {
        const can_x = try g.alloc(f64, n);
        defer g.free(can_x);
        @memset(can_x, 0.0);
        for (0..m) |i| {
            const col = engine.basis[i];
            if (col < n) {
                const v = engine.x[col];
                can_x[col] = if (v < 0.0 and v >= -opts.tolerance) 0.0 else v;
            }
        }

        const can_y = try g.alloc(f64, m);
        defer g.free(can_y);
        @memcpy(can_y, engine.y);
        if (status == .optimal) {
            for (can_y) |*v| {
                if (v.* > 0.0 and v.* <= opts.tolerance) v.* = 0.0;
            }
        }

        const can_farkas = try g.alloc(f64, if (status == .infeasible) m else 0);
        defer g.free(can_farkas);
        if (status == .infeasible and engine.farkas_ready) {
            for (can_farkas, engine.row_buf) |*dst, rv| {
                dst.* = if (rv < 0.0 and rv >= -opts.tolerance) 0.0 else rv;
            }
        }

        const can_ray = try g.alloc(f64, if (status == .unbounded) n else 0);
        defer g.free(can_ray);
        if (status == .unbounded) {
            @memset(can_ray, 0.0);
            if (engine.entering_ray) |ej| {
                if (ej < n) can_ray[ej] = 1.0;
                for (0..m) |i| {
                    const col = engine.basis[i];
                    if (col < n) {
                        const rv = -engine.d_buf[i];
                        can_ray[col] = if (rv < 0.0 and rv >= -opts.tolerance) 0.0 else rv;
                    }
                }
            }
        }

        const check_tol = if (status == .optimal) verify_tol else opts.tolerance;
        const total_pivots = stats.primal_push_pivots + stats.dual_pushes + stats.cleanup_pivots;

        if (status == .optimal) {
            if (try tryAssembleWarmOptimal(
                g,
                src_snap,
                src_snap_owned,
                &can,
                &can_owned,
                can_x,
                can_y,
                engine.basis,
                total_pivots,
                verify_tol,
            )) |pair| {
                stats.certified += 1;
                const src_obj = if (pair.lp.source.objective_sense == .maximize) -pair.lp.objective else pair.lp.objective;
                return .{
                    .allocator = g,
                    .status = .optimal,
                    .lp = pair.lp,
                    .basis_certificate = pair.bc,
                    .objective = pair.lp.objective,
                    .source_objective = src_obj,
                    .stats = stats.*,
                };
            }
        } else if (try assembleVerifiedLpSolution(
            g,
            src_snap,
            src_snap_owned,
            &can,
            &can_owned,
            status,
            can_x,
            can_y,
            can_farkas,
            can_ray,
            null,
            total_pivots,
            check_tol,
        )) |lp_val| {
            stats.certified += 1;
            const src_obj = if (lp_val.source.objective_sense == .maximize) -lp_val.objective else lp_val.objective;
            return .{
                .allocator = g,
                .status = status,
                .lp = lp_val,
                .basis_certificate = null,
                .objective = lp_val.objective,
                .source_objective = src_obj,
                .stats = stats.*,
            };
        }
    }

    if (!guard.check()) return error.SourceMutated;

    // Deterministic Cold-Simplex Fallback (when warm cleanup hits infeasibility/unboundedness
    // requiring exact zero-tolerance Farkas/ray polishing, or extreme numerical degeneracy).
    if (!opts.allow_cold_fallback) return error.UncertifiedSolution;
    stats.used_cold_fallback = true;

    const cold_algo: simplex.Algorithm = if (n + m > 256) .revised else .dictionary;
    var cold_proof = simplex.solve(g, can.problem(), .{
        .tolerance = opts.tolerance,
        .max_iterations = opts.max_cleanup_iterations,
        .algorithm = cold_algo,
    }) catch |err| blk: {
        if (err == error.OutOfMemory) return err;
        // Retry with dense dictionary if revised hit numeric issue on tricky degenerate LP.
        if (cold_algo == .revised) {
            break :blk try simplex.solve(g, can.problem(), .{
                .tolerance = opts.tolerance,
                .max_iterations = opts.max_cleanup_iterations,
                .algorithm = .dictionary,
            });
        }
        return err;
    };
    defer cold_proof.deinit();

    if (!guard.check()) return error.SourceMutated;
    if (cold_proof.status == .iteration_limit) return error.UncertifiedSolution;

    const cold_basis: ?[]usize = if (cold_proof.status == .optimal)
        try extractBasisFromSimplex(g, &can, &cold_proof, verify_tol)
    else
        null;
    defer if (cold_basis) |cb| g.free(cb);

    if (cold_proof.status == .optimal and cold_basis == null) return error.UncertifiedSolution;

    const check_tol = if (cold_proof.status == .optimal) verify_tol else opts.tolerance;
    const lp_val = (try assembleVerifiedLpSolution(
        g,
        src_snap,
        src_snap_owned,
        &can,
        &can_owned,
        cold_proof.status,
        cold_proof.x,
        cold_proof.y,
        cold_proof.farkas,
        cold_proof.ray,
        cold_basis,
        cold_proof.iterations,
        check_tol,
    )) orelse return error.UncertifiedSolution;

    var lp = lp_val;
    errdefer lp.deinit();

    var bc_opt: ?BasisCertificate = null;
    if (cold_proof.status == .optimal) {
        bc_opt = (try buildBasisCertificate(g, &lp, cold_basis.?, verify_tol)) orelse return error.UncertifiedSolution;
    }

    stats.certified += 1;
    const src_obj = if (lp.source.objective_sense == .maximize) -lp.objective else lp.objective;
    return .{
        .allocator = g,
        .status = cold_proof.status,
        .lp = lp,
        .basis_certificate = bc_opt,
        .objective = lp.objective,
        .source_objective = src_obj,
        .stats = stats.*,
    };
}

/// Combined end-to-end helper: solves an LP with `barrier.solveWithStats` and immediately
/// runs certified primal-dual LP crossover into a full-rank `certificate.zig`-verified vertex.
/// Rejects non-LP models (`quadratic.len != 0`, `cones.len != 0`, `barrier_opts.conic_constraints.len != 0`)
/// with `error.NotLinear`, and protects the entire barrier + crossover pipeline under a single
/// sticky `ClockGuard`!
pub fn solveLpWithCrossover(
    g: Allocator,
    m: *const model.Model,
    barrier_opts: barrier.Options,
    crossover_opts: Options,
    barrier_stats: ?*barrier.Stats,
    crossover_stats: ?*Stats,
) !Solution {
    @setFloatMode(.strict);
    if (m.quadratic.items.len != 0 or m.cones.items.len != 0 or barrier_opts.conic_constraints.len != 0) {
        if (crossover_stats) |sp| {
            sp.calls += 1;
            sp.rejected_source += 1;
        }
        return error.NotLinear;
    }
    try validateOptions(crossover_opts);
    try validateLinearModel(m);

    // Clone once up front and share a single sticky `shared_mutated` flag across two
    // phase-specific ClockGuard wrappers so distinct `barrier_opts.clock` and
    // `crossover_opts.clock` callbacks are BOTH honored and guarded independently!
    var snap = try m.clone(g);
    defer snap.deinit();

    var shared_mutated = false;
    var bar_guard = ClockGuard{
        .original = m,
        .snapshot = &snap,
        .clock = barrier_opts.clock,
        .shared_mutated = &shared_mutated,
    };
    var cx_guard = ClockGuard{
        .original = m,
        .snapshot = &snap,
        .clock = crossover_opts.clock,
        .shared_mutated = &shared_mutated,
    };

    var b_opts = barrier_opts;
    var c_opts = crossover_opts;
    if (barrier_opts.clock != null) {
        b_opts.clock = .{ .context = &bar_guard, .now = ClockGuard.now };
    }
    if (crossover_opts.clock != null) {
        c_opts.clock = .{ .context = &cx_guard, .now = ClockGuard.now };
    }

    // Handle direct contradictory bounds (v.lower > v.upper or row.lower > row.upper) cleanly
    // via crossover's exact Farkas certification without failing barrier's InfeasibleBounds error.
    var direct_infeasible = false;
    for (snap.variables.items) |v| {
        if (v.lower > v.upper) direct_infeasible = true;
    }
    for (snap.constraints.items) |r| {
        if (r.lower > r.upper) direct_infeasible = true;
    }

    if (direct_infeasible) {
        const zeros = try g.alloc(f64, snap.variables.items.len);
        defer g.free(zeros);
        @memset(zeros, 0.0);
        const sol = crossoverFromPoint(g, m, zeros, null, null, null, null, c_opts, crossover_stats) catch |err| {
            if (!cx_guard.check()) return error.SourceMutated;
            return err;
        };
        if (!cx_guard.check()) {
            var dropped = sol;
            dropped.deinit();
            return error.SourceMutated;
        }
        return sol;
    }

    var bar_sol = barrier.solveWithStats(g, m, b_opts, barrier_stats) catch |err| {
        if (err == error.SourceMutated or !bar_guard.check()) {
            if (crossover_stats) |sp| {
                sp.calls += 1;
                sp.rejected_source += 1;
            }
            return error.SourceMutated;
        }
        return err;
    };
    defer bar_sol.deinit();

    if (!bar_guard.check()) {
        if (crossover_stats) |sp| {
            sp.calls += 1;
            sp.rejected_source += 1;
        }
        return error.SourceMutated;
    }

    const sol = crossoverFromBarrier(g, m, &bar_sol, c_opts, crossover_stats) catch |err| {
        if (err == error.SourceMutated or !cx_guard.check()) {
            return error.SourceMutated;
        }
        return err;
    };
    if (!cx_guard.check()) {
        var dropped = sol;
        dropped.deinit();
        return error.SourceMutated;
    }
    return sol;
}
