//! Pure-Zig Sparse Fill-Reducing Ordering (Deterministic Quotient-Graph AMD +
//! Elimination-Tree Postordering) and Supernodal-Fused Sparse Regularized LDL^T
//! Factorization (`extremum.sparse_ldl`, v0.2.2).
//!
//! Designed for repeated numeric factorizations of symmetric positive-definite
//! (SPD) and symmetric quasi-definite (SQD) interior-point KKT systems:
//! - `Symbolic.analyzeUpper` / `Symbolic.analyzeCsc` computes a deterministic
//!   fill-reducing permutation (`Ordering.amd` + iterative `etree` postordering,
//!   or `Ordering.natural`), exact elimination tree (`etree`), pre-sorted CSC
//!   factor sparsity pattern (`l_ptr`, `l_idx`), precomputed CSR row-wise reach
//!   (`l_row_ptr`, `l_row_col`), and fundamental supernodes (`sn_ptr`, `sn_end`)
//!   ONCE per sparsity structure.
//! - `Numeric.init` allocates all numeric and solve scratch buffers ONCE.
//! - `Numeric.factor`, `Numeric.solve`, and `Numeric.solveRefined` perform ZERO
//!   heap allocations per call, using precomputed CSR reach, supernodal 4-column
//!   fused panel updates, and 4x unrolled scalar inner loops while preserving
//!   deterministic pivoting and subnormal pivot reciprocal-overflow guards.
const std = @import("std");
const sparse = @import("sparse.zig");
const Allocator = std.mem.Allocator;

pub const none: usize = std.math.maxInt(usize);

pub const Ordering = enum {
    natural,
    amd,
};

pub const NumericOptions = struct {
    /// Static diagonal regularization added to diagonal `j` as `sign(j) * static_reg_eps`.
    static_reg_eps: f64 = 0.0,
    /// Minimum acceptable pivot magnitude (or signed pivot when `dynamic_reg_delta > 0`).
    dynamic_reg_eps: f64 = 1e-14,
    /// When `> 0`, pivots violating `d_k * sign(k) <= dynamic_reg_eps` are shifted to
    /// `sign(k) * dynamic_reg_delta` instead of returning `error.Singular`.
    dynamic_reg_delta: f64 = 0.0,
    /// Optional expected pivot signs (`+1` or `-1`) in ORIGINAL unpermuted indices.
    /// When null, positive sign `+1` is assumed for static reg and raw pivot sign for dynamic reg.
    sign_pattern: ?[]const i8 = null,
};

pub const FactorInfo = struct {
    dynamic_reg_count: usize = 0,
    min_abs_pivot: f64 = 0.0,
};

pub const Symbolic = struct {
    allocator: Allocator,
    n: usize,
    ordering: Ordering,
    /// `perm[new_idx] = orig_idx`.
    perm: []usize,
    /// `inv_perm[orig_idx] = new_idx`.
    inv_perm: []usize,
    /// Permuted upper-triangular CSC pattern of `A_p = P A P^T` (always includes every diagonal).
    ap_ptr: []usize,
    ap_idx: []usize,
    /// Maps each input entry index to its slot in `ap_val` (or `none` if strictly lower in full CSC).
    map: []usize,
    /// Elimination tree of `A_p`: `etree[k] = parent` or `none`.
    etree: []usize,
    /// Exact strictly-lower CSC pattern of unit lower triangular factor `L` (sorted per column).
    l_ptr: []usize,
    l_idx: []usize,
    /// Precomputed strictly-lower CSR pattern of `L` (sorted ascending column index per row `k`).
    /// Eliminates runtime `etree` reach walks during repeated `Numeric.factor` calls.
    l_row_ptr: []usize,
    l_row_col: []usize,
    /// Fundamental supernode column partition: supernode `s` spans `[sn_ptr[s] .. sn_ptr[s + 1])`.
    sn_ptr: []usize,
    /// For each column `j`, `sn_end[j]` is the exclusive end of the supernode starting at `j`
    /// (or `j + 1` if `j` is not the start of a multi-column supernode).
    sn_end: []usize,
    num_supernodes: usize,
    nnz_a_upper: usize,
    nnz_l: usize,

    pub fn deinit(s: *Symbolic) void {
        const g = s.allocator;
        g.free(s.perm);
        g.free(s.inv_perm);
        g.free(s.ap_ptr);
        g.free(s.ap_idx);
        g.free(s.map);
        g.free(s.etree);
        g.free(s.l_ptr);
        g.free(s.l_idx);
        g.free(s.l_row_ptr);
        g.free(s.l_row_col);
        g.free(s.sn_ptr);
        g.free(s.sn_end);
        s.* = undefined;
    }

    /// Symbolic analysis from a strictly validated upper-triangular CSC pattern
    /// (`upper_ptr.len == n + 1`, column `j` has strictly increasing row indices `i <= j`).
    pub fn analyzeUpper(
        g: Allocator,
        n: usize,
        upper_ptr: []const usize,
        upper_idx: []const usize,
        ordering: Ordering,
    ) !Symbolic {
        if (n == std.math.maxInt(usize)) return error.DimensionOverflow;
        if (upper_ptr.len != n + 1) return error.DimensionMismatch;
        if (upper_ptr[0] != 0 or upper_ptr[n] != upper_idx.len) return error.InvalidMatrix;

        for (0..n) |j| {
            const start = upper_ptr[j];
            const end = upper_ptr[j + 1];
            if (start > end or end > upper_idx.len) return error.InvalidMatrix;
            var prev: usize = 0;
            for (start..end) |k| {
                const i = upper_idx[k];
                if (i > j) return error.InvalidMatrix;
                if (k > start and i <= prev) return error.InvalidMatrix;
                prev = i;
            }
        }

        const perm = try g.alloc(usize, n);
        var perm_owned = true;
        errdefer if (perm_owned) g.free(perm);

        const inv_perm = try g.alloc(usize, n);
        var inv_perm_owned = true;
        errdefer if (inv_perm_owned) g.free(inv_perm);

        switch (ordering) {
            .natural => {
                for (0..n) |i| {
                    perm[i] = i;
                    inv_perm[i] = i;
                }
            },
            .amd => try computeAmdOrdering(g, n, upper_ptr, upper_idx, perm, inv_perm),
        }

        const col_count = try g.alloc(usize, n);
        defer g.free(col_count);
        const has_diag = try g.alloc(bool, n);
        defer g.free(has_diag);
        const ap_ptr = try g.alloc(usize, n + 1);
        var ap_ptr_owned = true;
        errdefer if (ap_ptr_owned) g.free(ap_ptr);

        // Compute upper-triangular nnz (invariant under symmetric permutations).
        @memset(col_count, 0);
        @memset(has_diag, false);
        for (0..n) |j| {
            const pj = inv_perm[j];
            for (upper_ptr[j]..upper_ptr[j + 1]) |k| {
                const pi = inv_perm[upper_idx[k]];
                const c = @max(pi, pj);
                const r = @min(pi, pj);
                if (r == c) {
                    if (!has_diag[c]) {
                        has_diag[c] = true;
                        col_count[c] += 1;
                    }
                } else {
                    col_count[c] += 1;
                }
            }
        }
        for (0..n) |c| {
            if (!has_diag[c]) col_count[c] += 1;
        }
        ap_ptr[0] = 0;
        for (0..n) |c| {
            const add = @addWithOverflow(ap_ptr[c], col_count[c]);
            if (add[1] != 0) return error.DimensionOverflow;
            ap_ptr[c + 1] = add[0];
        }
        const nnz_ap = ap_ptr[n];

        const ap_idx = try g.alloc(usize, nnz_ap);
        var ap_idx_owned = true;
        errdefer if (ap_idx_owned) g.free(ap_idx);

        const orig_pos = try g.alloc(usize, nnz_ap);
        defer g.free(orig_pos);

        const next = try g.alloc(usize, n);
        defer g.free(next);

        const etree = try g.alloc(usize, n);
        var etree_owned = true;
        errdefer if (etree_owned) g.free(etree);

        const l_nz = try g.alloc(usize, n);
        defer g.free(l_nz);

        const flag = try g.alloc(usize, n);
        defer g.free(flag);

        // Build permuted A_p = P A P^T; for AMD, postorder the elimination tree to maximize
        // contiguous fundamental supernodes and L1 locality while preserving exact nnz(L).
        var pass: usize = 0;
        while (pass < 2) : (pass += 1) {
            if (pass == 1) {
                @memset(col_count, 0);
                @memset(has_diag, false);
                for (0..n) |j| {
                    const pj = inv_perm[j];
                    for (upper_ptr[j]..upper_ptr[j + 1]) |k| {
                        const pi = inv_perm[upper_idx[k]];
                        const c = @max(pi, pj);
                        const r = @min(pi, pj);
                        if (r == c) {
                            if (!has_diag[c]) {
                                has_diag[c] = true;
                                col_count[c] += 1;
                            }
                        } else {
                            col_count[c] += 1;
                        }
                    }
                }
                for (0..n) |c| {
                    if (!has_diag[c]) col_count[c] += 1;
                }
                ap_ptr[0] = 0;
                for (0..n) |c| ap_ptr[c + 1] = ap_ptr[c] + col_count[c];
            }

            @memcpy(next, ap_ptr[0..n]);
            for (0..n) |j| {
                const pj = inv_perm[j];
                for (upper_ptr[j]..upper_ptr[j + 1]) |k| {
                    const pi = inv_perm[upper_idx[k]];
                    const c = @max(pi, pj);
                    const r = @min(pi, pj);
                    const pos = next[c];
                    ap_idx[pos] = r;
                    orig_pos[pos] = k;
                    next[c] = pos + 1;
                }
            }
            for (0..n) |c| {
                if (!has_diag[c]) {
                    const pos = next[c];
                    ap_idx[pos] = c;
                    orig_pos[pos] = none;
                    next[c] = pos + 1;
                }
            }

            // Sort each column of A_p by ascending row index while keeping `orig_pos` aligned.
            for (0..n) |c| {
                const start = ap_ptr[c];
                const end = ap_ptr[c + 1];
                sortColumnPairs(ap_idx[start..end], orig_pos[start..end]);
            }

            // Tim Davis exact symbolic LDL^T: etree + exact column counts.
            for (0..n) |k| {
                etree[k] = none;
                flag[k] = k;
                l_nz[k] = 0;
                for (ap_ptr[k]..ap_ptr[k + 1]) |p| {
                    var i = ap_idx[p];
                    if (i < k) {
                        while (flag[i] != k) {
                            if (etree[i] == none) etree[i] = k;
                            l_nz[i] += 1;
                            flag[i] = k;
                            i = etree[i];
                        }
                    }
                }
            }

            if (pass == 0 and ordering == .amd and n > 2) {
                const post = try g.alloc(usize, n);
                defer g.free(post);
                try postorderEtree(g, n, etree, post);
                var changed = false;
                for (post, 0..) |pv, idx| {
                    if (pv != idx) {
                        changed = true;
                        break;
                    }
                }
                if (changed) {
                    const old_perm = try g.dupe(usize, perm);
                    defer g.free(old_perm);
                    for (0..n) |k| {
                        const orig = old_perm[post[k]];
                        perm[k] = orig;
                        inv_perm[orig] = k;
                    }
                    continue;
                }
            }
            break;
        }

        const map = try g.alloc(usize, upper_idx.len);
        var map_owned = true;
        errdefer if (map_owned) g.free(map);
        @memset(map, none);
        for (0..nnz_ap) |slot| {
            const orig_k = orig_pos[slot];
            if (orig_k != none) map[orig_k] = slot;
        }

        const l_ptr = try g.alloc(usize, n + 1);
        var l_ptr_owned = true;
        errdefer if (l_ptr_owned) g.free(l_ptr);

        l_ptr[0] = 0;
        for (0..n) |k| {
            const add = @addWithOverflow(l_ptr[k], l_nz[k]);
            if (add[1] != 0) return error.DimensionOverflow;
            l_ptr[k + 1] = add[0];
        }
        const nnz_l = l_ptr[n];

        const l_idx = try g.alloc(usize, nnz_l);
        var l_idx_owned = true;
        errdefer if (l_idx_owned) g.free(l_idx);

        @memcpy(next, l_ptr[0..n]);
        for (0..n) |k| {
            flag[k] = k;
            for (ap_ptr[k]..ap_ptr[k + 1]) |p| {
                var i = ap_idx[p];
                if (i < k) {
                    while (flag[i] != k) {
                        l_idx[next[i]] = k;
                        next[i] += 1;
                        flag[i] = k;
                        i = etree[i];
                    }
                }
            }
        }

        // Precompute CSR row-wise reach of L (ascending column indices per row k).
        const l_row_ptr = try g.alloc(usize, n + 1);
        var l_row_ptr_owned = true;
        errdefer if (l_row_ptr_owned) g.free(l_row_ptr);
        @memset(l_row_ptr, 0);
        for (l_idx) |r| l_row_ptr[r + 1] += 1;
        for (0..n) |k| l_row_ptr[k + 1] += l_row_ptr[k];

        const l_row_col = try g.alloc(usize, nnz_l);
        var l_row_col_owned = true;
        errdefer if (l_row_col_owned) g.free(l_row_col);
        @memcpy(next, l_row_ptr[0..n]);
        for (0..n) |i| {
            for (l_ptr[i]..l_ptr[i + 1]) |p| {
                const r = l_idx[p];
                l_row_col[next[r]] = i;
                next[r] += 1;
            }
        }

        // Detect contiguous supernodes where consecutive columns satisfy
        // etree[j] == j + 1 and struct(L[:, j]) \ {j + 1} == struct(L[:, j + 1]).
        const sn_end = try g.alloc(usize, n);
        var sn_end_owned = true;
        errdefer if (sn_end_owned) g.free(sn_end);
        var num_sn: usize = 0;
        {
            var j: usize = 0;
            while (j < n) {
                var end = j + 1;
                while (end < n and etree[end - 1] == end and
                    (l_ptr[end] - l_ptr[end - 1]) == (l_ptr[end + 1] - l_ptr[end]) + 1)
                {
                    std.debug.assert(l_idx[l_ptr[end - 1]] == end);
                    std.debug.assert(std.mem.eql(
                        usize,
                        l_idx[l_ptr[end - 1] + 1 .. l_ptr[end]],
                        l_idx[l_ptr[end]..l_ptr[end + 1]],
                    ));
                    end += 1;
                }
                sn_end[j] = end;
                for (j + 1..end) |c| sn_end[c] = c + 1;
                num_sn += 1;
                j = end;
            }
        }

        const sn_ptr = try g.alloc(usize, num_sn + 1);
        var sn_ptr_owned = true;
        errdefer if (sn_ptr_owned) g.free(sn_ptr);
        {
            var sn_i: usize = 0;
            var j: usize = 0;
            while (j < n) {
                sn_ptr[sn_i] = j;
                sn_i += 1;
                j = sn_end[j];
            }
            sn_ptr[num_sn] = n;
        }

        perm_owned = false;
        inv_perm_owned = false;
        ap_ptr_owned = false;
        ap_idx_owned = false;
        map_owned = false;
        etree_owned = false;
        l_ptr_owned = false;
        l_idx_owned = false;
        l_row_ptr_owned = false;
        l_row_col_owned = false;
        sn_end_owned = false;
        sn_ptr_owned = false;

        return .{
            .allocator = g,
            .n = n,
            .ordering = ordering,
            .perm = perm,
            .inv_perm = inv_perm,
            .ap_ptr = ap_ptr,
            .ap_idx = ap_idx,
            .map = map,
            .etree = etree,
            .l_ptr = l_ptr,
            .l_idx = l_idx,
            .l_row_ptr = l_row_ptr,
            .l_row_col = l_row_col,
            .sn_ptr = sn_ptr,
            .sn_end = sn_end,
            .num_supernodes = num_sn,
            .nnz_a_upper = nnz_ap,
            .nnz_l = nnz_l,
        };
    }

    /// Symbolic analysis from a full symmetric `sparse.CscMatrix`.
    /// Validates square dimensions, finiteness, valid sorted CSC structure, and symmetry in O(nnz log d).
    pub fn analyzeCsc(g: Allocator, a: sparse.CscMatrix, ordering: Ordering) !Symbolic {
        if (a.rows != a.cols) return error.InvalidMatrix;
        const n = a.rows;
        if (n == std.math.maxInt(usize)) return error.DimensionOverflow;
        if (a.ptr.len != n + 1 or a.index.len != a.value.len or a.ptr[0] != 0 or a.ptr[n] != a.index.len) {
            return error.InvalidMatrix;
        }
        for (a.value) |v| if (!std.math.isFinite(v)) return error.InvalidMatrix;

        // Validate sorted column indices first so binary search for symmetry check is sound.
        for (0..n) |j| {
            const start = a.ptr[j];
            const end = a.ptr[j + 1];
            if (start > end or end > a.index.len) return error.InvalidMatrix;
            var prev: usize = 0;
            for (start..end) |k| {
                const i = a.index[k];
                if (i >= n) return error.InvalidMatrix;
                if (k > start and i <= prev) return error.InvalidMatrix;
                prev = i;
            }
        }

        // Check symmetry and count upper-triangular nonzeros.
        const upper_ptr = try g.alloc(usize, n + 1);
        defer g.free(upper_ptr);
        upper_ptr[0] = 0;

        for (0..n) |j| {
            var count: usize = 0;
            for (a.ptr[j]..a.ptr[j + 1]) |k| {
                const i = a.index[k];
                const v = a.value[k];
                if (i != j) {
                    const col_i = a.index[a.ptr[i]..a.ptr[i + 1]];
                    if (binarySearchUsize(col_i, j)) |rel| {
                        const twin = a.value[a.ptr[i] + rel];
                        if (@abs(v - twin) > 1e-10) return error.NotSymmetric;
                    } else {
                        if (@abs(v) > 1e-10) return error.NotSymmetric;
                    }
                }
                if (i <= j) count += 1;
            }
            upper_ptr[j + 1] = upper_ptr[j] + count;
        }

        const upper_nnz = upper_ptr[n];
        const upper_idx = try g.alloc(usize, upper_nnz);
        defer g.free(upper_idx);
        const upper_to_full = try g.alloc(usize, upper_nnz);
        defer g.free(upper_to_full);

        var pos: usize = 0;
        for (0..n) |j| {
            for (a.ptr[j]..a.ptr[j + 1]) |k| {
                const i = a.index[k];
                if (i <= j) {
                    upper_idx[pos] = i;
                    upper_to_full[pos] = k;
                    pos += 1;
                }
            }
        }

        var sym = try analyzeUpper(g, n, upper_ptr, upper_idx, ordering);
        errdefer sym.deinit();

        // Remap `sym.map` so it indexes directly into full `a.value`.
        const full_map = try g.alloc(usize, a.value.len);
        @memset(full_map, none);
        for (0..upper_nnz) |uk| {
            full_map[upper_to_full[uk]] = sym.map[uk];
        }
        g.free(sym.map);
        sym.map = full_map;
        return sym;
    }

    /// Look up the slot in `ap_val` for original symmetric entry `(i, j)` in O(log d).
    pub fn findSlot(s: *const Symbolic, orig_i: usize, orig_j: usize) ?usize {
        if (orig_i >= s.n or orig_j >= s.n) return null;
        const pi = s.inv_perm[orig_i];
        const pj = s.inv_perm[orig_j];
        const r = @min(pi, pj);
        const c = @max(pi, pj);
        const col = s.ap_idx[s.ap_ptr[c]..s.ap_ptr[c + 1]];
        const rel = binarySearchUsize(col, r) orelse return null;
        return s.ap_ptr[c] + rel;
    }
};

/// Reusable numeric sparse LDL^T storage and solve scratch buffers.
/// After `Numeric.init`, `loadValues`, `factor`, `solve`, and `solveRefined` perform ZERO allocations.
pub const Numeric = struct {
    allocator: Allocator,
    n: usize,
    ap_val: []f64,
    l_val: []f64,
    d: []f64,
    d_inv: []f64,
    y: []f64,
    l_next: []usize,
    work_bp: []f64,
    work_xp: []f64,
    work_res: []f64,
    work_corr: []f64,
    last_signs: []i8,
    last_static_reg_eps: f64 = 0.0,

    pub fn init(g: Allocator, sym: *const Symbolic) !Numeric {
        const n = sym.n;
        const ap_val = try g.alloc(f64, sym.nnz_a_upper);
        var ap_val_owned = true;
        errdefer if (ap_val_owned) g.free(ap_val);
        @memset(ap_val, 0);

        const l_val = try g.alloc(f64, sym.nnz_l);
        var l_val_owned = true;
        errdefer if (l_val_owned) g.free(l_val);
        @memset(l_val, 0);

        const d = try g.alloc(f64, n);
        var d_owned = true;
        errdefer if (d_owned) g.free(d);
        @memset(d, 0);

        const d_inv = try g.alloc(f64, n);
        var d_inv_owned = true;
        errdefer if (d_inv_owned) g.free(d_inv);
        @memset(d_inv, 0);

        const y = try g.alloc(f64, n);
        var y_owned = true;
        errdefer if (y_owned) g.free(y);
        @memset(y, 0);

        const l_next = try g.alloc(usize, n);
        var l_next_owned = true;
        errdefer if (l_next_owned) g.free(l_next);

        const work_bp = try g.alloc(f64, n);
        var bp_owned = true;
        errdefer if (bp_owned) g.free(work_bp);

        const work_xp = try g.alloc(f64, n);
        var xp_owned = true;
        errdefer if (xp_owned) g.free(work_xp);

        const work_res = try g.alloc(f64, n);
        var res_owned = true;
        errdefer if (res_owned) g.free(work_res);

        const work_corr = try g.alloc(f64, n);
        var corr_owned = true;
        errdefer if (corr_owned) g.free(work_corr);

        const last_signs = try g.alloc(i8, n);
        @memset(last_signs, 1);

        ap_val_owned = false;
        l_val_owned = false;
        d_owned = false;
        d_inv_owned = false;
        y_owned = false;
        l_next_owned = false;
        bp_owned = false;
        xp_owned = false;
        res_owned = false;
        corr_owned = false;

        return .{
            .allocator = g,
            .n = n,
            .ap_val = ap_val,
            .l_val = l_val,
            .d = d,
            .d_inv = d_inv,
            .y = y,
            .l_next = l_next,
            .work_bp = work_bp,
            .work_xp = work_xp,
            .work_res = work_res,
            .work_corr = work_corr,
            .last_signs = last_signs,
        };
    }

    pub fn deinit(num: *Numeric) void {
        const g = num.allocator;
        g.free(num.ap_val);
        g.free(num.l_val);
        g.free(num.d);
        g.free(num.d_inv);
        g.free(num.y);
        g.free(num.l_next);
        g.free(num.work_bp);
        g.free(num.work_xp);
        g.free(num.work_res);
        g.free(num.work_corr);
        g.free(num.last_signs);
        num.* = undefined;
    }

    /// Zero `ap_val` and scatter numeric values corresponding to `sym.map`.
    pub fn loadValues(num: *Numeric, sym: *const Symbolic, values: []const f64) !void {
        if (num.n != sym.n or num.ap_val.len != sym.nnz_a_upper or values.len != sym.map.len) {
            return error.DimensionMismatch;
        }
        @memset(num.ap_val, 0.0);
        for (values, sym.map) |v, slot| {
            if (!std.math.isFinite(v)) return error.InvalidMatrix;
            if (slot != none) num.ap_val[slot] = v;
        }
    }

    /// Up-looking sparse numeric LDL^T factorization on `num.ap_val` using precomputed `sym`
    /// (precomputed CSR reach + supernodal 4-column fused panel updates + 4x unrolled scalar fallback).
    /// Performs ZERO heap allocations. Preserves deterministic pivoting & subnormal pivot fail-closed guard.
    pub fn factor(num: *Numeric, sym: *const Symbolic, opts: NumericOptions) !FactorInfo {
        if (num.n != sym.n or num.ap_val.len != sym.nnz_a_upper or num.l_val.len != sym.nnz_l) {
            return error.DimensionMismatch;
        }
        if (!std.math.isFinite(opts.static_reg_eps) or opts.static_reg_eps < 0 or
            !std.math.isFinite(opts.dynamic_reg_eps) or opts.dynamic_reg_eps < 0 or
            !std.math.isFinite(opts.dynamic_reg_delta) or opts.dynamic_reg_delta < 0)
        {
            return error.InvalidMatrix;
        }
        if (opts.sign_pattern) |sp| {
            if (sp.len != sym.n) return error.DimensionMismatch;
        }

        const n = sym.n;
        num.last_static_reg_eps = opts.static_reg_eps;
        const has_sign_pattern = opts.sign_pattern != null;
        if (opts.sign_pattern) |sp| {
            for (0..n) |k| num.last_signs[k] = if (sp[sym.perm[k]] < 0) -1 else 1;
        } else {
            @memset(num.last_signs, 1);
        }
        if (n == 0) return .{ .dynamic_reg_count = 0, .min_abs_pivot = 0.0 };

        for (num.ap_val) |v| if (!std.math.isFinite(v)) return error.InvalidMatrix;

        @memset(num.y, 0.0);
        @memcpy(num.l_next, sym.l_ptr[0..n]);

        var dyn_count: usize = 0;
        var min_abs_piv: f64 = std.math.inf(f64);

        const ap_ptr = sym.ap_ptr;
        const ap_idx = sym.ap_idx;
        const ap_val = num.ap_val;
        const l_ptr = sym.l_ptr;
        const l_idx = sym.l_idx;
        const l_val = num.l_val;
        const l_next = num.l_next;
        const l_row_ptr = sym.l_row_ptr;
        const l_row_col = sym.l_row_col;
        const sn_end = sym.sn_end;
        const last_signs = num.last_signs;
        const y = num.y;
        const d = num.d;
        const d_inv = num.d_inv;
        const has_static_reg = opts.static_reg_eps > 0.0;
        const has_dyn_reg = opts.dynamic_reg_delta > 0.0;

        for (0..n) |k| {
            // Every column of A_p is strictly sorted and guaranteed to contain diagonal at ap_end - 1.
            const ap_start = ap_ptr[k];
            const ap_end = ap_ptr[k + 1];
            const diag_pos = ap_end - 1;
            std.debug.assert(ap_idx[diag_pos] == k);
            for (ap_start..diag_pos) |p| {
                y[ap_idx[p]] = ap_val[p];
            }
            var d_k = ap_val[diag_pos];
            if (has_static_reg) {
                const sgn: f64 = if (last_signs[k] < 0) -1.0 else 1.0;
                d_k += sgn * opts.static_reg_eps;
            }

            const r_start = l_row_ptr[k];
            const r_end = l_row_ptr[k + 1];
            var rp = r_start;
            while (rp < r_end) {
                const s = l_row_col[rp];
                const se = sn_end[s];
                const w = se - s;
                if (w >= 2 and k >= se) {
                    // Supernodal fused update: columns [s .. se) share identical off-diagonal row indices below se.
                    // 1. Resolve dense w x w unit-lower triangle inside [s .. se) with zero indirect indexing.
                    for (0..w) |c| {
                        const yc = y[s + c];
                        if (yc == 0.0) continue;
                        const pb = l_ptr[s + c];
                        for (c + 1..w) |r| {
                            y[s + r] -= l_val[pb + (r - c - 1)] * yc;
                        }
                    }

                    // 2. Fused 4-column panel scatter into shared off-diagonal rows `< k`.
                    const tail_base = l_ptr[se - 1];
                    const off_count = l_next[se - 1] - tail_base;
                    if (off_count > 0) {
                        const rows = l_idx[tail_base .. tail_base + off_count];
                        var c: usize = 0;
                        while (c + 4 <= w) : (c += 4) {
                            const y0 = y[s + c];
                            const y1 = y[s + c + 1];
                            const y2 = y[s + c + 2];
                            const y3 = y[s + c + 3];
                            if (y0 == 0.0 and y1 == 0.0 and y2 == 0.0 and y3 == 0.0) continue;
                            const v0 = l_val[l_ptr[s + c] + (w - 1 - c) ..][0..off_count];
                            const v1 = l_val[l_ptr[s + c + 1] + (w - 2 - c) ..][0..off_count];
                            const v2 = l_val[l_ptr[s + c + 2] + (w - 3 - c) ..][0..off_count];
                            const v3 = l_val[l_ptr[s + c + 3] + (w - 4 - c) ..][0..off_count];
                            for (0..off_count) |t| {
                                y[rows[t]] -= (v0[t] * y0 + v1[t] * y1) + (v2[t] * y2 + v3[t] * y3);
                            }
                        }
                        while (c + 2 <= w) : (c += 2) {
                            const y0 = y[s + c];
                            const y1 = y[s + c + 1];
                            if (y0 == 0.0 and y1 == 0.0) continue;
                            const v0 = l_val[l_ptr[s + c] + (w - 1 - c) ..][0..off_count];
                            const v1 = l_val[l_ptr[s + c + 1] + (w - 2 - c) ..][0..off_count];
                            for (0..off_count) |t| {
                                y[rows[t]] -= v0[t] * y0 + v1[t] * y1;
                            }
                        }
                        if (c < w) {
                            const yc = y[s + c];
                            if (yc != 0.0) {
                                const vc = l_val[l_ptr[s + c] + (w - 1 - c) ..][0..off_count];
                                for (0..off_count) |t| {
                                    y[rows[t]] -= vc[t] * yc;
                                }
                            }
                        }
                    }

                    // 3. Emit L[k, s..se), accumulate D_k, advance l_next, and clear y[s..se).
                    for (0..w) |c| {
                        const col = s + c;
                        const yc = y[col];
                        y[col] = 0.0;
                        const p2 = l_next[col];
                        const l_kc = yc * d_inv[col];
                        d_k -= l_kc * yc;
                        std.debug.assert(l_idx[p2] == k);
                        l_val[p2] = l_kc;
                        l_next[col] = p2 + 1;
                    }
                    rp += w;
                } else if (w >= 2) {
                    // Row `k` lies strictly inside supernode `[s .. se)` (`s < k < se`):
                    // columns `s .. k - 1` have contiguous triangle entries `s+c+1 .. k-1` (zero l_idx reads).
                    const sub_w = k - s;
                    for (0..sub_w) |c| {
                        const col = s + c;
                        const yc = y[col];
                        y[col] = 0.0;
                        const p2 = l_next[col];
                        if (yc != 0.0) {
                            const pb = l_ptr[col];
                            for (c + 1..sub_w) |r| {
                                y[s + r] -= l_val[pb + (r - c - 1)] * yc;
                            }
                            const l_kc = yc * d_inv[col];
                            d_k -= l_kc * yc;
                            std.debug.assert(l_idx[p2] == k);
                            l_val[p2] = l_kc;
                        } else {
                            std.debug.assert(l_idx[p2] == k);
                            l_val[p2] = 0.0;
                        }
                        l_next[col] = p2 + 1;
                    }
                    rp += sub_w;
                } else {
                    // Scalar column path with 4x unrolled inner scatter (strictly distinct l_idx entries).
                    const yi = y[s];
                    y[s] = 0.0;
                    const p2 = l_next[s];
                    if (yi != 0.0) {
                        var p = l_ptr[s];
                        while (p + 4 <= p2) : (p += 4) {
                            const r0 = l_idx[p];
                            const r1 = l_idx[p + 1];
                            const r2 = l_idx[p + 2];
                            const r3 = l_idx[p + 3];
                            y[r0] -= l_val[p] * yi;
                            y[r1] -= l_val[p + 1] * yi;
                            y[r2] -= l_val[p + 2] * yi;
                            y[r3] -= l_val[p + 3] * yi;
                        }
                        while (p < p2) : (p += 1) {
                            y[l_idx[p]] -= l_val[p] * yi;
                        }
                        const l_ki = yi * d_inv[s];
                        d_k -= l_ki * yi;
                        std.debug.assert(l_idx[p2] == k);
                        l_val[p2] = l_ki;
                    } else {
                        std.debug.assert(l_idx[p2] == k);
                        l_val[p2] = 0.0;
                    }
                    l_next[s] = p2 + 1;
                    rp += 1;
                }
            }
            std.debug.assert(y[k] == 0.0);

            if (!std.math.isFinite(d_k)) return error.Singular;
            if (has_dyn_reg) {
                const expected_sign: f64 = if (has_sign_pattern)
                    (if (last_signs[k] < 0) -1.0 else 1.0)
                else
                    (if (d_k < 0) -1.0 else 1.0);
                if (d_k * expected_sign <= opts.dynamic_reg_eps or !std.math.isFinite(1.0 / d_k)) {
                    d_k = expected_sign * opts.dynamic_reg_delta;
                    dyn_count += 1;
                }
            } else {
                if (@abs(d_k) <= opts.dynamic_reg_eps) return error.Singular;
            }

            const inv_dk = 1.0 / d_k;
            if (!std.math.isFinite(inv_dk)) return error.Singular;

            d[k] = d_k;
            d_inv[k] = inv_dk;
            const abs_p = @abs(d_k);
            if (abs_p < min_abs_piv) min_abs_piv = abs_p;
        }

        return .{
            .dynamic_reg_count = dyn_count,
            .min_abs_pivot = if (std.math.isFinite(min_abs_piv)) min_abs_piv else 0.0,
        };
    }

    fn solvePermutedInPlace(num: *const Numeric, sym: *const Symbolic, w: []f64) void {
        const n = sym.n;
        const l_ptr = sym.l_ptr;
        const l_idx = sym.l_idx;
        const l_val = num.l_val;
        const d_inv = num.d_inv;
        const sn_ptr = sym.sn_ptr;
        const num_sn = sym.num_supernodes;

        // Forward solve: L w = w (supernode-fused + 4x unrolled scalar fallback)
        for (0..num_sn) |sn| {
            const s = sn_ptr[sn];
            const e = sn_ptr[sn + 1];
            const width = e - s;
            if (width == 1) {
                const ws = w[s];
                if (ws == 0.0) continue;
                var p = l_ptr[s];
                const pend = l_ptr[s + 1];
                while (p + 4 <= pend) : (p += 4) {
                    const r0 = l_idx[p];
                    const r1 = l_idx[p + 1];
                    const r2 = l_idx[p + 2];
                    const r3 = l_idx[p + 3];
                    w[r0] -= l_val[p] * ws;
                    w[r1] -= l_val[p + 1] * ws;
                    w[r2] -= l_val[p + 2] * ws;
                    w[r3] -= l_val[p + 3] * ws;
                }
                while (p < pend) : (p += 1) {
                    w[l_idx[p]] -= l_val[p] * ws;
                }
            } else {
                // Dense unit-lower triangle on w[s..e]
                for (0..width) |c| {
                    const wc = w[s + c];
                    if (wc == 0.0) continue;
                    const pb = l_ptr[s + c];
                    for (c + 1..width) |r| {
                        w[s + r] -= l_val[pb + (r - c - 1)] * wc;
                    }
                }
                // Fused panel scatter into shared off-diagonal rows below e
                const tail_start = l_ptr[e - 1];
                const tail_len = l_ptr[e] - tail_start;
                if (tail_len > 0) {
                    const rows = l_idx[tail_start .. tail_start + tail_len];
                    var c: usize = 0;
                    while (c + 4 <= width) : (c += 4) {
                        const w0 = w[s + c];
                        const w1 = w[s + c + 1];
                        const w2 = w[s + c + 2];
                        const w3 = w[s + c + 3];
                        if (w0 == 0.0 and w1 == 0.0 and w2 == 0.0 and w3 == 0.0) continue;
                        const v0 = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                        const v1 = l_val[l_ptr[s + c + 1] + (width - 2 - c) ..][0..tail_len];
                        const v2 = l_val[l_ptr[s + c + 2] + (width - 3 - c) ..][0..tail_len];
                        const v3 = l_val[l_ptr[s + c + 3] + (width - 4 - c) ..][0..tail_len];
                        for (0..tail_len) |t| {
                            w[rows[t]] -= (v0[t] * w0 + v1[t] * w1) + (v2[t] * w2 + v3[t] * w3);
                        }
                    }
                    while (c + 2 <= width) : (c += 2) {
                        const w0 = w[s + c];
                        const w1 = w[s + c + 1];
                        if (w0 == 0.0 and w1 == 0.0) continue;
                        const v0 = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                        const v1 = l_val[l_ptr[s + c + 1] + (width - 2 - c) ..][0..tail_len];
                        for (0..tail_len) |t| {
                            w[rows[t]] -= v0[t] * w0 + v1[t] * w1;
                        }
                    }
                    if (c < width) {
                        const wc = w[s + c];
                        if (wc != 0.0) {
                            const vc = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                            for (0..tail_len) |t| {
                                w[rows[t]] -= vc[t] * wc;
                            }
                        }
                    }
                }
            }
        }

        // Diagonal solve: D w = w
        for (0..n) |j| {
            w[j] *= d_inv[j];
        }

        // Backward solve: L^T w = w (supernode-fused + 4-way unrolled scalar accumulator)
        var sn = num_sn;
        while (sn > 0) {
            sn -= 1;
            const s = sn_ptr[sn];
            const e = sn_ptr[sn + 1];
            const width = e - s;
            if (width == 1) {
                var ws = w[s];
                var p = l_ptr[s];
                const pend = l_ptr[s + 1];
                if (pend - p >= 4) {
                    var a0: f64 = 0.0;
                    var a1: f64 = 0.0;
                    var a2: f64 = 0.0;
                    var a3: f64 = 0.0;
                    while (p + 4 <= pend) : (p += 4) {
                        a0 += l_val[p] * w[l_idx[p]];
                        a1 += l_val[p + 1] * w[l_idx[p + 1]];
                        a2 += l_val[p + 2] * w[l_idx[p + 2]];
                        a3 += l_val[p + 3] * w[l_idx[p + 3]];
                    }
                    ws -= (a0 + a1) + (a2 + a3);
                }
                while (p < pend) : (p += 1) {
                    ws -= l_val[p] * w[l_idx[p]];
                }
                w[s] = ws;
            } else {
                // Fused panel gather from shared off-diagonal rows below e
                const tail_start = l_ptr[e - 1];
                const tail_len = l_ptr[e] - tail_start;
                if (tail_len > 0) {
                    const rows = l_idx[tail_start .. tail_start + tail_len];
                    var c: usize = 0;
                    while (c + 4 <= width) : (c += 4) {
                        var w0 = w[s + c];
                        var w1 = w[s + c + 1];
                        var w2 = w[s + c + 2];
                        var w3 = w[s + c + 3];
                        const v0 = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                        const v1 = l_val[l_ptr[s + c + 1] + (width - 2 - c) ..][0..tail_len];
                        const v2 = l_val[l_ptr[s + c + 2] + (width - 3 - c) ..][0..tail_len];
                        const v3 = l_val[l_ptr[s + c + 3] + (width - 4 - c) ..][0..tail_len];
                        for (0..tail_len) |t| {
                            const wr = w[rows[t]];
                            w0 -= v0[t] * wr;
                            w1 -= v1[t] * wr;
                            w2 -= v2[t] * wr;
                            w3 -= v3[t] * wr;
                        }
                        w[s + c] = w0;
                        w[s + c + 1] = w1;
                        w[s + c + 2] = w2;
                        w[s + c + 3] = w3;
                    }
                    while (c + 2 <= width) : (c += 2) {
                        var w0 = w[s + c];
                        var w1 = w[s + c + 1];
                        const v0 = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                        const v1 = l_val[l_ptr[s + c + 1] + (width - 2 - c) ..][0..tail_len];
                        for (0..tail_len) |t| {
                            const wr = w[rows[t]];
                            w0 -= v0[t] * wr;
                            w1 -= v1[t] * wr;
                        }
                        w[s + c] = w0;
                        w[s + c + 1] = w1;
                    }
                    if (c < width) {
                        var wc = w[s + c];
                        const vc = l_val[l_ptr[s + c] + (width - 1 - c) ..][0..tail_len];
                        for (0..tail_len) |t| {
                            wc -= vc[t] * w[rows[t]];
                        }
                        w[s + c] = wc;
                    }
                }
                // Dense unit-upper triangle on w[s..e]
                var c = width;
                while (c > 0) {
                    c -= 1;
                    var wc = w[s + c];
                    const pb = l_ptr[s + c];
                    for (c + 1..width) |r| {
                        wc -= l_val[pb + (r - c - 1)] * w[s + r];
                    }
                    w[s + c] = wc;
                }
            }
        }
    }

    fn computePermutedResidual(num: *const Numeric, sym: *const Symbolic, bp: []const f64, xp: []const f64, res: []f64) f64 {
        const n = sym.n;
        const ap_ptr = sym.ap_ptr;
        const ap_idx = sym.ap_idx;
        const ap_val = num.ap_val;
        const has_reg = num.last_static_reg_eps > 0.0;
        const reg_eps = num.last_static_reg_eps;
        const last_signs = num.last_signs;
        @memcpy(res, bp);
        for (0..n) |j| {
            const xj = xp[j];
            const start = ap_ptr[j];
            const diag_pos = ap_ptr[j + 1] - 1;
            var acc_j: f64 = ap_val[diag_pos] * xj;
            if (has_reg) {
                const sgn: f64 = if (last_signs[j] < 0) -1.0 else 1.0;
                acc_j += sgn * reg_eps * xj;
            }
            for (start..diag_pos) |p| {
                const i = ap_idx[p];
                const aij = ap_val[p];
                res[i] -= aij * xj;
                acc_j += aij * xp[i];
            }
            res[j] -= acc_j;
        }
        var max_r: f64 = 0.0;
        for (res) |rv| {
            if (!std.math.isFinite(rv)) return std.math.inf(f64);
            max_r = @max(max_r, @abs(rv));
        }
        return max_r;
    }

    /// Solve `A x = rhs` without iterative refinement. Zero heap allocations.
    pub fn solve(num: *Numeric, sym: *const Symbolic, rhs: []const f64, sol: []f64) !void {
        if (num.n != sym.n or rhs.len != sym.n or sol.len != sym.n) return error.DimensionMismatch;
        const n = sym.n;
        if (n == 0) return;
        for (0..n) |k| num.work_xp[k] = rhs[sym.perm[k]];
        num.solvePermutedInPlace(sym, num.work_xp);
        for (0..n) |k| sol[sym.perm[k]] = num.work_xp[k];
    }

    /// Solve `A x = rhs` with sparse symmetric iterative refinement in permuted space.
    /// Zero heap allocations. Runs in O((1 + refine_steps) * (nnz(L) + nnz(A))).
    pub fn solveRefined(num: *Numeric, sym: *const Symbolic, rhs: []const f64, sol: []f64, max_refine_steps: usize) !void {
        if (num.n != sym.n or rhs.len != sym.n or sol.len != sym.n) return error.DimensionMismatch;
        const n = sym.n;
        if (n == 0) return;

        var rhs_norm: f64 = 0.0;
        for (0..n) |k| {
            const v = rhs[sym.perm[k]];
            num.work_bp[k] = v;
            num.work_xp[k] = v;
            rhs_norm = @max(rhs_norm, @abs(v));
        }
        num.solvePermutedInPlace(sym, num.work_xp);

        if (max_refine_steps > 0) {
            const stop_tol = 1e-14 * (1.0 + rhs_norm);
            var cur_res = num.work_res;
            var next_res = num.work_corr;
            var prev_res = num.computePermutedResidual(sym, num.work_bp, num.work_xp, cur_res);
            var step: usize = 0;
            while (step < max_refine_steps and prev_res > stop_tol and std.math.isFinite(prev_res)) : (step += 1) {
                // Solve in-place on `cur_res` (zero-copy) so `cur_res` becomes the correction vector.
                num.solvePermutedInPlace(sym, cur_res);
                var corr_finite = true;
                for (cur_res) |cv| {
                    if (!std.math.isFinite(cv)) {
                        corr_finite = false;
                        break;
                    }
                }
                if (!corr_finite) break;
                for (num.work_xp, cur_res) |*x, c| x.* += c;
                const new_res = num.computePermutedResidual(sym, num.work_bp, num.work_xp, next_res);
                if (!std.math.isFinite(new_res) or new_res > prev_res * 1.05) {
                    // Revert non-improving refinement step using the correction still in `cur_res`.
                    for (num.work_xp, cur_res) |*x, c| x.* -= c;
                    break;
                }
                prev_res = new_res;
                std.mem.swap([]f64, &cur_res, &next_res);
            }
        }

        for (0..n) |k| sol[sym.perm[k]] = num.work_xp[k];
    }
};

/// Convenience owning wrapper combining `Symbolic` + `Numeric` for one-shot or repeated CSC solves.
pub const SparseLdlt = struct {
    symbolic: Symbolic,
    numeric: Numeric,
    info: FactorInfo,

    pub fn factor(g: Allocator, a: sparse.CscMatrix, ordering: Ordering, opts: NumericOptions) !SparseLdlt {
        var sym = try Symbolic.analyzeCsc(g, a, ordering);
        var sym_owned = true;
        errdefer if (sym_owned) sym.deinit();

        var num = try Numeric.init(g, &sym);
        var num_owned = true;
        errdefer if (num_owned) num.deinit();

        try num.loadValues(&sym, a.value);
        const info = try num.factor(&sym, opts);

        sym_owned = false;
        num_owned = false;
        return .{ .symbolic = sym, .numeric = num, .info = info };
    }

    pub fn deinit(f: *SparseLdlt) void {
        f.numeric.deinit();
        f.symbolic.deinit();
        f.* = undefined;
    }

    pub fn refactor(f: *SparseLdlt, a: sparse.CscMatrix, opts: NumericOptions) !FactorInfo {
        if (a.rows != f.symbolic.n or a.cols != f.symbolic.n or a.value.len != f.symbolic.map.len) {
            return error.DimensionMismatch;
        }
        try f.numeric.loadValues(&f.symbolic, a.value);
        f.info = try f.numeric.factor(&f.symbolic, opts);
        return f.info;
    }

    pub fn solve(f: *SparseLdlt, rhs: []const f64, sol: []f64) !void {
        try f.numeric.solve(&f.symbolic, rhs, sol);
    }

    pub fn solveRefined(f: *SparseLdlt, rhs: []const f64, sol: []f64, max_refine_steps: usize) !void {
        try f.numeric.solveRefined(&f.symbolic, rhs, sol, max_refine_steps);
    }
};

// ---------------------------------------------------------------------------
// Deterministic Quotient-Graph Approximate Minimum Degree (AMD) Ordering
// ---------------------------------------------------------------------------

const HeapNode = struct {
    deg: usize,
    v: usize,
};

const MinHeap = struct {
    items: []HeapNode,
    pos: []usize,
    len: usize,

    fn less(a: HeapNode, b: HeapNode) bool {
        return a.deg < b.deg or (a.deg == b.deg and a.v < b.v);
    }

    fn swapAt(h: *MinHeap, i: usize, j: usize) void {
        const tmp = h.items[i];
        h.items[i] = h.items[j];
        h.items[j] = tmp;
        h.pos[h.items[i].v] = i;
        h.pos[h.items[j].v] = j;
    }

    fn siftUp(h: *MinHeap, start: usize) void {
        var i = start;
        while (i > 0) {
            const p = (i - 1) / 2;
            if (!less(h.items[i], h.items[p])) break;
            h.swapAt(i, p);
            i = p;
        }
    }

    fn siftDown(h: *MinHeap, start: usize) void {
        var i = start;
        while (true) {
            const left = 2 * i + 1;
            if (left >= h.len) break;
            var best = left;
            const right = left + 1;
            if (right < h.len and less(h.items[right], h.items[left])) best = right;
            if (!less(h.items[best], h.items[i])) break;
            h.swapAt(i, best);
            i = best;
        }
    }

    fn push(h: *MinHeap, deg: usize, v: usize) void {
        const idx = h.len;
        h.items[idx] = .{ .deg = deg, .v = v };
        h.pos[v] = idx;
        h.len += 1;
        h.siftUp(idx);
    }

    fn popMin(h: *MinHeap) HeapNode {
        const top = h.items[0];
        h.len -= 1;
        h.pos[top.v] = none;
        if (h.len > 0) {
            h.items[0] = h.items[h.len];
            h.pos[h.items[0].v] = 0;
            h.siftDown(0);
        }
        return top;
    }

    fn updateKey(h: *MinHeap, v: usize, new_deg: usize) void {
        const idx = h.pos[v];
        if (idx == none) return;
        const old_deg = h.items[idx].deg;
        h.items[idx].deg = new_deg;
        if (new_deg < old_deg) {
            h.siftUp(idx);
        } else if (new_deg > old_deg) {
            h.siftDown(idx);
        }
    }
};

fn computeAmdOrdering(
    g: Allocator,
    n: usize,
    upper_ptr: []const usize,
    upper_idx: []const usize,
    perm: []usize,
    inv_perm: []usize,
) !void {
    if (n == 0) return;
    if (n == 1) {
        perm[0] = 0;
        inv_perm[0] = 0;
        return;
    }

    const init_deg = try g.alloc(usize, n);
    defer g.free(init_deg);
    @memset(init_deg, 0);

    for (0..n) |j| {
        for (upper_ptr[j]..upper_ptr[j + 1]) |k| {
            const i = upper_idx[k];
            if (i < j) {
                init_deg[i] += 1;
                init_deg[j] += 1;
            }
        }
    }

    // Standard AMD dense-vertex deferral: vertices with degree >= max(32, 10*sqrt(n))
    // (when n > 64) are placed at the end of the ordering in ascending (deg, id) order.
    const dense_thresh: usize = if (n > 64)
        @max(@as(usize, 32), 10 * @as(usize, @intCast(std.math.sqrt(n))))
    else
        n;

    const is_dense = try g.alloc(bool, n);
    defer g.free(is_dense);
    var n_sparse: usize = 0;
    for (0..n) |v| {
        if (init_deg[v] >= dense_thresh) {
            is_dense[v] = true;
        } else {
            is_dense[v] = false;
            n_sparse += 1;
        }
    }

    const adj_vars = try g.alloc(std.ArrayList(usize), n);
    @memset(adj_vars, .empty);
    defer {
        for (adj_vars) |*list| list.deinit(g);
        g.free(adj_vars);
    }
    const adj_elems = try g.alloc(std.ArrayList(usize), n);
    @memset(adj_elems, .empty);
    defer {
        for (adj_elems) |*list| list.deinit(g);
        g.free(adj_elems);
    }
    const elem_vars = try g.alloc(std.ArrayList(usize), n);
    @memset(elem_vars, .empty);
    defer {
        for (elem_vars) |*list| list.deinit(g);
        g.free(elem_vars);
    }

    for (0..n) |j| {
        if (is_dense[j]) continue;
        for (upper_ptr[j]..upper_ptr[j + 1]) |k| {
            const i = upper_idx[k];
            if (i < j and !is_dense[i]) {
                try adj_vars[i].append(g, j);
                try adj_vars[j].append(g, i);
            }
        }
    }

    const is_element = try g.alloc(bool, n);
    defer g.free(is_element);
    @memset(is_element, false);

    const absorbed = try g.alloc(bool, n);
    defer g.free(absorbed);
    @memset(absorbed, false);

    const mark = try g.alloc(u64, n);
    defer g.free(mark);
    @memset(mark, 0);

    const w_mark = try g.alloc(u64, n);
    defer g.free(w_mark);
    @memset(w_mark, 0);

    const w_ext = try g.alloc(usize, n);
    defer g.free(w_ext);
    @memset(w_ext, 0);

    const heap_items = try g.alloc(HeapNode, n);
    defer g.free(heap_items);
    const heap_pos = try g.alloc(usize, n);
    defer g.free(heap_pos);
    @memset(heap_pos, none);

    var heap = MinHeap{ .items = heap_items, .pos = heap_pos, .len = 0 };
    for (0..n) |v| {
        if (!is_dense[v]) heap.push(adj_vars[v].items.len, v);
    }

    var tag: u64 = 0;
    var w_tag: u64 = 0;

    for (0..n_sparse) |step| {
        const picked = heap.popMin();
        const p = picked.v;
        perm[step] = p;
        inv_perm[p] = step;
        is_element[p] = true;

        tag += 1;
        mark[p] = tag;

        // Form new element L_p = (adj_vars[p] \cap active) \cup \bigcup_{e \in adj_elems[p]} L_e.
        for (adj_vars[p].items) |u| {
            if (!is_element[u] and mark[u] != tag) {
                mark[u] = tag;
                try elem_vars[p].append(g, u);
            }
        }
        for (adj_elems[p].items) |e| {
            if (absorbed[e]) continue;
            absorbed[e] = true;
            for (elem_vars[e].items) |u| {
                if (!is_element[u] and mark[u] != tag) {
                    mark[u] = tag;
                    try elem_vars[p].append(g, u);
                }
            }
            elem_vars[e].clearAndFree(g);
        }
        adj_vars[p].clearAndFree(g);
        adj_elems[p].clearAndFree(g);

        const lp = elem_vars[p].items;
        if (lp.len == 0) continue;

        // Pass 1: prune absorbed elements & variables now covered by element p, and attach p.
        for (lp) |i| {
            var w_v: usize = 0;
            for (adj_vars[i].items) |u| {
                if (!is_element[u] and mark[u] != tag) {
                    adj_vars[i].items[w_v] = u;
                    w_v += 1;
                }
            }
            adj_vars[i].items.len = w_v;

            var w_e: usize = 0;
            for (adj_elems[i].items) |e| {
                if (!absorbed[e]) {
                    adj_elems[i].items[w_e] = e;
                    w_e += 1;
                }
            }
            adj_elems[i].items.len = w_e;
            try adj_elems[i].append(g, p);
        }

        // Amestoy-Davis-Duff external element degree calculation: w_ext[e] = |L_e \ L_p|.
        w_tag += 1;
        for (lp) |i| {
            for (adj_elems[i].items) |e| {
                if (e == p or absorbed[e]) continue;
                if (w_mark[e] != w_tag) {
                    w_mark[e] = w_tag;
                    w_ext[e] = elem_vars[e].items.len;
                }
                w_ext[e] -= 1;
                if (w_ext[e] == 0) {
                    // Aggressive absorption: L_e \subseteq L_p!
                    absorbed[e] = true;
                    elem_vars[e].clearAndFree(g);
                }
            }
        }

        // Pass 2: prune newly absorbed elements and update AMD approximate degree in heap.
        const max_rem_deg = n_sparse - step - 1;
        const clique_deg = lp.len - 1;
        for (lp) |i| {
            var w_e: usize = 0;
            var ext_sum: usize = 0;
            for (adj_elems[i].items) |e| {
                if (absorbed[e]) continue;
                adj_elems[i].items[w_e] = e;
                w_e += 1;
                if (e != p) ext_sum +|= w_ext[e];
            }
            adj_elems[i].items.len = w_e;
            const approx_deg = @min(max_rem_deg, clique_deg +| adj_vars[i].items.len +| ext_sum);
            heap.updateKey(i, approx_deg);
        }
    }

    // Place deferred dense vertices at the end in deterministic (init_deg, vertex_id) order.
    if (n_sparse < n) {
        const dense_nodes = try g.alloc(HeapNode, n - n_sparse);
        defer g.free(dense_nodes);
        var di: usize = 0;
        for (0..n) |v| {
            if (is_dense[v]) {
                dense_nodes[di] = .{ .deg = init_deg[v], .v = v };
                di += 1;
            }
        }
        std.mem.sort(HeapNode, dense_nodes, {}, struct {
            fn less(_: void, a: HeapNode, b: HeapNode) bool {
                return a.deg < b.deg or (a.deg == b.deg and a.v < b.v);
            }
        }.less);
        for (dense_nodes, 0..) |dn, idx| {
            const pos = n_sparse + idx;
            perm[pos] = dn.v;
            inv_perm[dn.v] = pos;
        }
    }
}

/// Deterministic iterative DFS postordering of elimination tree `etree`.
/// Preserves exact `nnz(L)` and topological invariants while placing subtrees
/// contiguously to maximize fundamental supernode widths and L1 cache locality.
fn postorderEtree(g: Allocator, n: usize, etree: []const usize, post: []usize) !void {
    const first_child = try g.alloc(usize, n);
    defer g.free(first_child);
    @memset(first_child, none);

    const next_sibling = try g.alloc(usize, n);
    defer g.free(next_sibling);
    @memset(next_sibling, none);

    // Traverse descending so each parent's child list is ordered by strictly ascending node id.
    var k = n;
    while (k > 0) {
        k -= 1;
        const p = etree[k];
        if (p != none) {
            next_sibling[k] = first_child[p];
            first_child[p] = k;
        }
    }

    const child_cur = try g.dupe(usize, first_child);
    defer g.free(child_cur);
    const stack = try g.alloc(usize, n);
    defer g.free(stack);

    var out_idx: usize = 0;
    for (0..n) |root| {
        if (etree[root] != none) continue;
        var sp: usize = 1;
        stack[0] = root;
        while (sp > 0) {
            const u = stack[sp - 1];
            const ch = child_cur[u];
            if (ch != none) {
                child_cur[u] = next_sibling[ch];
                stack[sp] = ch;
                sp += 1;
            } else {
                sp -= 1;
                post[out_idx] = u;
                out_idx += 1;
            }
        }
    }
    std.debug.assert(out_idx == n);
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

fn sortColumnPairs(keys: []usize, payloads: []usize) void {
    // Column lengths are typically small; use Shell/insertion sort for zero allocation & O(d log d).
    const len = keys.len;
    if (len <= 1) return;
    if (len <= 32) {
        for (1..len) |i| {
            const k = keys[i];
            const p = payloads[i];
            var j = i;
            while (j > 0 and keys[j - 1] > k) : (j -= 1) {
                keys[j] = keys[j - 1];
                payloads[j] = payloads[j - 1];
            }
            keys[j] = k;
            payloads[j] = p;
        }
        return;
    }
    // In-place heapsort for larger columns (guaranteed O(d log d), zero allocation).
    var start = len / 2;
    while (start > 0) {
        start -= 1;
        siftDownPairs(keys, payloads, start, len);
    }
    var end = len;
    while (end > 1) {
        end -= 1;
        std.mem.swap(usize, &keys[0], &keys[end]);
        std.mem.swap(usize, &payloads[0], &payloads[end]);
        siftDownPairs(keys, payloads, 0, end);
    }
}

fn siftDownPairs(keys: []usize, payloads: []usize, root: usize, end: usize) void {
    var r = root;
    while (true) {
        const left = 2 * r + 1;
        if (left >= end) break;
        var swap_idx = r;
        if (keys[swap_idx] < keys[left]) swap_idx = left;
        const right = left + 1;
        if (right < end and keys[swap_idx] < keys[right]) swap_idx = right;
        if (swap_idx == r) break;
        std.mem.swap(usize, &keys[r], &keys[swap_idx]);
        std.mem.swap(usize, &payloads[r], &payloads[swap_idx]);
        r = swap_idx;
    }
}
