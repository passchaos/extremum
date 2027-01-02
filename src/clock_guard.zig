//! Shared, linked observer state: nested stages inherit upstream stop/deadline
//! state instead of inferring it from a frozen timestamp.
const std = @import("std");

pub const Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 };

pub fn elapsedNs(now: i128, start: i128) u64 {
    if (now <= start) return 0;
    const sub = @subWithOverflow(now, start);
    if (sub[1] != 0) return std.math.maxInt(u64);
    return @intCast(@min(sub[0], @as(i128, std.math.maxInt(u64))));
}

pub const ObserverLatch = struct {
    budget_ns: ?u64 = null,
    start: ?i128 = null,
    last: i128 = 0,
    stopped: bool = false,
    expired: bool = false,
    mutated: bool = false,
    /// Always linked for shared source-mutation rejection, even across distinct
    /// stage clock identities.
    source_parent: ?*ObserverLatch = null,
    /// Linked ONLY when this latch shares the SAME deadline identity as the
    /// parent (same `(context, now)` clock or wrapping an outer guard of that
    /// same deadline).
    deadline_parent: ?*ObserverLatch = null,

    pub fn linkShared(parent: ?*ObserverLatch, budget_ns: ?u64) ObserverLatch {
        return .{
            .budget_ns = budget_ns,
            .source_parent = parent,
            .deadline_parent = parent,
        };
    }

    pub fn hasBudget(latch: *const ObserverLatch) bool {
        if (latch.budget_ns != null) return true;
        if (latch.deadline_parent) |dp| return dp.hasBudget();
        return false;
    }

    pub fn sync(latch: *ObserverLatch) void {
        if (latch.source_parent) |sp| {
            sp.sync();
            if (sp.mutated) {
                latch.last = sp.last;
                latch.mutated = true;
                latch.stopped = true;
            }
        }
        if (latch.deadline_parent) |dp| {
            if (latch.source_parent == null or latch.source_parent.? != dp) {
                dp.sync();
            }
            if (dp.mutated) {
                latch.last = dp.last;
                latch.mutated = true;
                latch.stopped = true;
                if (latch.source_parent) |sp| {
                    if (sp != dp) sp.rejectSource();
                }
            } else if (dp.expired or dp.stopped) {
                latch.last = dp.last;
                latch.stopped = true;
                latch.expired = latch.expired or dp.expired or !dp.mutated;
            }
        }
    }

    pub fn observe(latch: *ObserverLatch, tick: i128) void {
        latch.sync();
        if (latch.stopped) return;
        latch.last = tick;
        if (latch.start == null) latch.start = tick;
        if (latch.budget_ns) |budget| {
            if (latch.elapsed(latch.start.?) >= budget) latch.expire();
        }
    }

    pub fn expire(latch: *ObserverLatch) void {
        latch.expired = true;
        latch.stopped = true;
        if (latch.deadline_parent) |dp| dp.expire();
    }

    /// Local-only freeze for stage-local cleanup after an ignorable skip or
    /// non-deadline fallback. Never propagates upward to parent latches.
    pub fn stop(latch: *ObserverLatch) void {
        latch.stopped = true;
    }

    pub fn rejectSource(latch: *ObserverLatch) void {
        latch.mutated = true;
        latch.stopped = true;
        if (latch.source_parent) |sp| sp.rejectSource();
        if (latch.deadline_parent) |dp| {
            if (latch.source_parent == null or latch.source_parent.? != dp) {
                dp.rejectSource();
            }
        }
    }

    pub fn elapsed(latch: *const ObserverLatch, start: i128) u64 {
        return elapsedNs(latch.last, start);
    }
};

/// Every new guarded clock uses this same recognizable callback and context type.
/// Source validators remain module-specific; parent state travels explicitly.
pub const GuardedClock = struct {
    inner: ?Clock,
    observer: *ObserverLatch,
    validation_context: *anyopaque,
    validate: *const fn (*anyopaque) bool,
    // A stage may have a different timestamp domain from the outer solver.
    // Poll the outer clock separately rather than comparing unlike epochs.
    deadline_clock: ?*GuardedClock = null,

    pub fn upstream(clock: anytype) ?*ObserverLatch {
        if (clock.now != now) return null;
        const wrapped: *GuardedClock = @ptrCast(@alignCast(clock.context));
        return wrapped.observer;
    }

    /// A wrapper over a caller clock retains that caller's deadline identity;
    /// a separately polled `deadline_clock` does not change its own identity.
    pub fn callerIdentity(c: anytype) Clock {
        if (c.now == now) {
            const wrapped: *GuardedClock = @ptrCast(@alignCast(c.context));
            if (wrapped.inner) |inner| return callerIdentity(inner);
        }
        return .{ .context = c.context, .now = c.now };
    }

    pub fn sameDeadline(a: anytype, b: anytype) bool {
        const ca = callerIdentity(a);
        const cb = callerIdentity(b);
        return ca.context == cb.context and ca.now == cb.now;
    }

    pub fn upstreamMutated(maybe_clock: anytype) bool {
        const c = maybe_clock orelse return false;
        const parent = upstream(c) orelse return false;
        parent.sync();
        return parent.mutated;
    }

    pub fn upstreamExpired(maybe_clock: anytype) bool {
        const c = maybe_clock orelse return false;
        const parent = upstream(c) orelse return false;
        parent.sync();
        return !parent.mutated and (parent.expired or parent.stopped);
    }

    pub fn budgetExceeded(maybe_clock: anytype, max_time_ns: ?u64, start: i128) bool {
        const c = maybe_clock orelse return false;
        return budgetExceededWithUpstream(c, max_time_ns, start, upstream(c));
    }

    /// Legacy module-specific validators may wrap a recognizable guarded clock.
    /// Check that upstream latch before AND after their observation rather than
    /// allowing a frozen `last` to start a new positive-budget window.
    pub fn budgetExceededWithUpstream(c: anytype, max_time_ns: ?u64, start: i128, parent_opt: ?*ObserverLatch) bool {
        if (parent_opt) |parent| {
            parent.sync();
            if (parent.mutated) return false;
            if (parent.expired or parent.stopped) return true;
        }
        const should_poll = max_time_ns != null or (parent_opt != null and parent_opt.?.hasBudget());
        if (!should_poll) return false;
        const now_tick = c.now(c.context);
        if (parent_opt) |parent| {
            parent.sync();
            if (parent.mutated) return false;
            if (parent.expired or parent.stopped) return true;
        }
        if (max_time_ns) |budget_ns| {
            if (elapsedNs(now_tick, start) >= budget_ns) return true;
        }
        return false;
    }

    pub fn now(context: *anyopaque) i128 {
        const wrapped: *GuardedClock = @ptrCast(@alignCast(context));
        const latch = wrapped.observer;
        latch.sync();
        if (!wrapped.validate(wrapped.validation_context)) latch.rejectSource();
        if (latch.stopped) return latch.last;
        if (wrapped.deadline_clock) |outer| {
            _ = now(outer);
            latch.sync();
            if (!wrapped.validate(wrapped.validation_context)) latch.rejectSource();
            if (outer.observer.mutated) {
                latch.rejectSource();
            } else if (outer.observer.expired or outer.observer.stopped) {
                latch.expired = true;
                latch.stopped = true;
            }
            if (latch.stopped) return latch.last;
        }
        const tick = if (wrapped.inner) |c| c.now(c.context) else 0;
        if (wrapped.inner) |c| {
            if (upstream(c)) |parent| {
                parent.sync();
                if (parent.mutated) {
                    latch.rejectSource();
                } else if (parent.expired) {
                    latch.last = parent.last;
                    latch.expire();
                } else if (parent.stopped) {
                    latch.last = parent.last;
                    latch.stop();
                }
            }
        }
        latch.observe(tick);
        // observe synchronizes the upstream latch AFTER the upstream callback.
        if (!wrapped.validate(wrapped.validation_context)) latch.rejectSource();
        return latch.last;
    }
};

test "ClockGuard linked deadlines, local-only stop, distinct parents, source rejection and saturating elapsed overflow" {
    var parent = ObserverLatch{ .budget_ns = 100 };
    parent.observe(0);
    var child = ObserverLatch.linkShared(&parent, 100);
    child.observe(60);
    parent.observe(110);
    child.observe(110);
    try std.testing.expect(parent.expired and child.expired and child.stopped);
    try std.testing.expectEqual(@as(i128, 110), child.last);
    try std.testing.expectEqual(std.math.maxInt(u64), elapsedNs(std.math.maxInt(i128), std.math.minInt(i128)));
    try std.testing.expectEqual(@as(u64, 0), elapsedNs(-10, 10));

    // Shared deadline_parent propagates child expiry upward.
    var p2 = ObserverLatch{};
    var c2 = ObserverLatch.linkShared(&p2, 0);
    c2.observe(7);
    try std.testing.expect(p2.expired and c2.expired);

    // Local stop() NEVER propagates upward to parent.
    var p_local = ObserverLatch{};
    var c_local = ObserverLatch.linkShared(&p_local, null);
    c_local.stop();
    try std.testing.expect(c_local.stopped);
    try std.testing.expect(!p_local.stopped and !p_local.expired and !p_local.mutated);

    // Distinct stage latch: source_parent only (deadline_parent = null) does NOT expire outer
    // on stage budget expiry, while still propagating source rejection unconditionally!
    var p_outer = ObserverLatch{ .budget_ns = 10_000_000_000 };
    p_outer.observe(10);
    var c_stage = ObserverLatch{ .budget_ns = 0, .source_parent = &p_outer, .deadline_parent = null };
    c_stage.observe(10);
    try std.testing.expect(c_stage.expired and c_stage.stopped);
    try std.testing.expect(!p_outer.expired and !p_outer.stopped and !p_outer.mutated);

    var p3 = ObserverLatch{};
    var c3 = ObserverLatch{ .source_parent = &p3, .deadline_parent = null };
    c3.rejectSource();
    try std.testing.expect(p3.mutated and p3.stopped);
    var sibling = ObserverLatch{ .source_parent = &p3, .deadline_parent = null };
    sibling.sync();
    try std.testing.expect(sibling.mutated and sibling.stopped);
}
