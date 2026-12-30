//! Free/fixed whitespace MPS and the linear CPLEX LP grammar. Input names are
//! borrowed only during parsing; returned models never borrow input storage.
const std = @import("std");
const model = @import("model.zig");
const Allocator = std.mem.Allocator;
fn eq(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}
fn number(t: []const u8) !f64 {
    var buf: [128]u8 = undefined;
    if (t.len > buf.len) return error.InvalidNumber;
    for (t, 0..) |c, i| buf[i] = if (c == 'D' or c == 'd') 'e' else c;
    const n = std.fmt.parseFloat(f64, buf[0..t.len]) catch return error.InvalidNumber;
    if (!std.math.isFinite(n)) return error.InvalidNumber;
    return n;
}
const Names = std.StringHashMapUnmanaged(usize);
fn variable(m: *model.Model, names: *Names, name: []const u8) !usize {
    if (names.get(name)) |j| return j;
    const j = try m.addVar(0, model.inf, 0);
    try names.put(m.allocator, name, j);
    return j;
}
fn objective(m: *model.Model, terms: []const model.Term) !void {
    const sums = try m.allocator.alloc(@import("certificate.zig").Sum, m.variables.items.len);
    defer m.allocator.free(sums);
    @memset(sums, .{});
    for (terms) |t| sums[t.variable].add(t.coefficient, 1);
    for (m.variables.items, sums) |*v, sum| v.cost = sum.exactValue() orelse return error.UnrepresentableCoefficient;
}
const Definition = struct { kind: u8, rhs: f64 = 0, range: ?f64 = null, terms: std.ArrayList(model.Term) = .empty };
pub fn parseMps(g: Allocator, text: []const u8) !model.Model {
    var m = model.Model.init(g);
    errdefer m.deinit();
    var names: Names = .empty;
    defer names.deinit(g);
    var rows: Names = .empty;
    defer rows.deinit(g);
    var defs: std.ArrayList(Definition) = .empty;
    defer {
        for (defs.items) |*r| r.terms.deinit(g);
        defs.deinit(g);
    }
    var objective_name: []const u8 = "";
    var objective_terms: std.ArrayList(model.Term) = .empty;
    defer objective_terms.deinit(g);
    var section: []const u8 = "";
    var integer = false;
    var maximize = false;
    var ended = false;
    var rhs_name: ?[]const u8 = null;
    var range_name: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \r\t");
        if (line.len == 0 or line[0] == '*') continue;
        var tokens: std.ArrayList([]const u8) = .empty;
        defer tokens.deinit(g);
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        while (it.next()) |t| try tokens.append(g, t);
        const t = tokens.items;
        if (t.len == 0) continue;
        if (eq(t[0], "NAME")) {
            section = "NAME";
            continue;
        }
        if (eq(t[0], "ENDATA")) {
            ended = true;
            break;
        }
        if (eq(t[0], "OBJSENSE")) {
            section = "OBJSENSE";
            if (t.len > 1) maximize = eq(t[1], "MAX");
            continue;
        }
        if (eq(t[0], "ROWS") or eq(t[0], "COLUMNS") or eq(t[0], "RHS") or eq(t[0], "RANGES") or eq(t[0], "BOUNDS")) {
            section = t[0];
            continue;
        }
        if (eq(section, "OBJSENSE")) {
            if (!eq(t[0], "MIN") and !eq(t[0], "MAX")) return error.InvalidMps;
            maximize = eq(t[0], "MAX");
        } else if (eq(section, "ROWS")) {
            if (t.len != 2 or t[0].len != 1) return error.InvalidMps;
            const k = t[0][0];
            if (k == 'N') {
                if (objective_name.len == 0) objective_name = t[1];
                continue;
            }
            if (k != 'E' and k != 'L' and k != 'G') return error.InvalidMps;
            if (rows.contains(t[1])) return error.DuplicateRow;
            try rows.put(g, t[1], defs.items.len);
            try defs.append(g, .{ .kind = k });
        } else if (eq(section, "COLUMNS")) {
            if (t.len >= 3 and eq(t[1], "'MARKER'")) {
                integer = eq(t[2], "'INTORG'");
                if (!integer and !eq(t[2], "'INTEND'")) return error.InvalidMps;
                continue;
            }
            if (t.len < 3 or t.len % 2 != 1) return error.InvalidMps;
            const j = try variable(&m, &names, t[0]);
            if (integer) m.variables.items[j].kind = .integer;
            var k: usize = 1;
            while (k < t.len) : (k += 2) {
                const v = try number(t[k + 1]);
                if (std.mem.eql(u8, t[k], objective_name)) try objective_terms.append(g, .{ .variable = j, .coefficient = if (maximize) -v else v }) else {
                    const r = rows.get(t[k]) orelse return error.UnknownRow;
                    try defs.items[r].terms.append(g, .{ .variable = j, .coefficient = v });
                }
            }
        } else if (eq(section, "RHS") or eq(section, "RANGES")) {
            if (t.len < 3 or t.len % 2 != 1) return error.InvalidMps;
            const chosen = if (eq(section, "RHS")) &rhs_name else &range_name;
            if (chosen.* == null) chosen.* = t[0];
            if (!std.mem.eql(u8, chosen.*.?, t[0])) continue;
            var k: usize = 1;
            while (k < t.len) : (k += 2) {
                const v = try number(t[k + 1]);
                if (std.mem.eql(u8, t[k], objective_name)) {
                    if (eq(section, "RHS")) m.objective_offset = if (maximize) v else -v;
                    continue;
                }
                const r = rows.get(t[k]) orelse return error.UnknownRow;
                if (eq(section, "RHS")) defs.items[r].rhs = v else defs.items[r].range = v;
            }
        } else if (eq(section, "BOUNDS")) {
            if (t.len < 3 or t.len > 4) return error.InvalidMps;
            const j = try variable(&m, &names, t[2]);
            const v = &m.variables.items[j];
            const b = if (t.len == 4) try number(t[3]) else @as(f64, 0);
            if (eq(t[0], "LO")) v.lower = b else if (eq(t[0], "UP")) v.upper = b else if (eq(t[0], "FX")) {
                v.lower = b;
                v.upper = b;
            } else if (eq(t[0], "FR")) {
                v.lower = -model.inf;
                v.upper = model.inf;
            } else if (eq(t[0], "MI")) v.lower = -model.inf else if (eq(t[0], "PL")) v.upper = model.inf else if (eq(t[0], "BV")) {
                v.lower = 0;
                v.upper = 1;
                v.kind = .binary;
            } else if (eq(t[0], "LI")) {
                v.lower = b;
                v.kind = .integer;
            } else if (eq(t[0], "UI")) {
                v.upper = b;
                v.kind = .integer;
            } else return error.UnsupportedBound;
        } else return error.InvalidMps;
    }
    if (!ended or objective_name.len == 0) return error.InvalidMps;
    m.objective_sense = if (maximize) .maximize else .minimize;
    for (defs.items) |r| {
        var lower = if (r.kind == 'L') -model.inf else r.rhs;
        var upper = if (r.kind == 'G') model.inf else r.rhs;
        if (r.range) |v| {
            if (r.kind == 'L') lower = r.rhs - @abs(v) else if (r.kind == 'G') upper = r.rhs + @abs(v) else if (v >= 0) upper = r.rhs + v else lower = r.rhs + v;
        }
        _ = try m.addConstraint(r.terms.items, lower, upper);
    }
    try objective(&m, objective_terms.items);
    return m;
}
const Token = struct { text: []const u8 };
const Parser = struct {
    g: Allocator,
    m: model.Model,
    names: Names = .empty,
    tokens: std.ArrayList(Token) = .empty,
    pos: usize = 0,
    fn deinit(p: *Parser) void {
        p.names.deinit(p.g);
        p.tokens.deinit(p.g);
    }
    fn peek(p: *Parser) []const u8 {
        return if (p.pos < p.tokens.items.len) p.tokens.items[p.pos].text else "";
    }
    fn take(p: *Parser) []const u8 {
        const t = p.peek();
        if (t.len != 0) p.pos += 1;
        return t;
    }
    fn isSection(p: *Parser) bool {
        const t = p.peek();
        return eq(t, "subject") or eq(t, "such") or eq(t, "st") or eq(t, "s.t.") or eq(t, "bounds") or eq(t, "binary") or eq(t, "binaries") or eq(t, "general") or eq(t, "generals") or eq(t, "integer") or eq(t, "integers") or eq(t, "end");
    }
    fn label(p: *Parser) void {
        if (p.pos + 1 < p.tokens.items.len and eq(p.tokens.items[p.pos + 1].text, ":")) p.pos += 2;
    }
    fn signedNumber(p: *Parser) !f64 {
        var s: f64 = 1;
        if (eq(p.peek(), "-")) {
            s = -1;
            p.pos += 1;
        } else if (eq(p.peek(), "+")) p.pos += 1;
        return s * try number(p.take());
    }
    fn expression(p: *Parser, terms: *std.ArrayList(model.Term)) !f64 {
        var constant = @import("certificate.zig").Sum{};
        var first = true;
        while (p.peek().len != 0 and !p.isSection() and !eq(p.peek(), "<=") and !eq(p.peek(), ">=") and !eq(p.peek(), "=")) {
            var sign: f64 = 1;
            if (eq(p.peek(), "-")) {
                sign = -1;
                p.pos += 1;
            } else if (eq(p.peek(), "+")) p.pos += 1 else if (!first) return error.InvalidLp;
            first = false;
            const t = p.take();
            if (t.len == 0) return error.InvalidLp;
            const n = number(t) catch null;
            if (n) |v| {
                if (p.peek().len == 0 or p.isSection() or eq(p.peek(), "+") or eq(p.peek(), "-") or eq(p.peek(), "<=") or eq(p.peek(), ">=") or eq(p.peek(), "=")) {
                    constant.add(sign * v, 1);
                    continue;
                }
                if (eq(p.peek(), "*")) p.pos += 1;
                const j = try variable(&p.m, &p.names, p.take());
                try terms.append(p.g, .{ .variable = j, .coefficient = sign * v });
            } else {
                const j = try variable(&p.m, &p.names, t);
                try terms.append(p.g, .{ .variable = j, .coefficient = sign });
            }
        }
        return constant.exactValue() orelse error.UnrepresentableCoefficient;
    }
};
fn lex(p: *Parser, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (std.ascii.isWhitespace(text[i])) {
            i += 1;
            continue;
        }
        if (text[i] == '\\') {
            while (i < text.len and text[i] != '\n') : (i += 1) {}
            continue;
        }
        const start = i;
        const c = text[i];
        if (std.mem.indexOfScalar(u8, "[]^", c) != null) return error.UnsupportedLpFeature;
        i += 1;
        if (c == '<' or c == '>') {
            if (i >= text.len or text[i] != '=') return error.InvalidLp;
            i += 1;
        } else if (c == '+' or c == '-' or c == '=' or c == ':' or c == '*') {} else if (std.ascii.isDigit(c) or c == '.') {
            while (i < text.len and (std.ascii.isDigit(text[i]) or text[i] == '.')) : (i += 1) {}
            if (i < text.len and (text[i] == 'e' or text[i] == 'E')) {
                i += 1;
                if (i < text.len and (text[i] == '+' or text[i] == '-')) i += 1;
                while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
            }
        } else {
            while (i < text.len and !std.ascii.isWhitespace(text[i]) and std.mem.indexOfScalar(u8, "+-<>=:*", text[i]) == null) : (i += 1) {}
        }
        try p.tokens.append(p.g, .{ .text = text[start..i] });
    }
}
pub fn parseLp(g: Allocator, text: []const u8) !model.Model {
    var p = Parser{ .g = g, .m = model.Model.init(g) };
    defer p.deinit();
    errdefer p.m.deinit();
    try lex(&p, text);
    const sense = p.take();
    const maximize = eq(sense, "maximize") or eq(sense, "max");
    if (!maximize and !eq(sense, "minimize") and !eq(sense, "min")) return error.InvalidLp;
    var terms: std.ArrayList(model.Term) = .empty;
    defer terms.deinit(g);
    p.label();
    const constant = try p.expression(&terms);
    p.m.objective_sense = if (maximize) .maximize else .minimize;
    p.m.objective_offset = if (maximize) -constant else constant;
    if (maximize) for (terms.items) |*t| {
        t.coefficient = -t.coefficient;
    };
    try objective(&p.m, terms.items);
    var section: enum { rows, bounds, integer, binary } = .rows;
    var ended = false;
    while (p.peek().len != 0) {
        const t = p.peek();
        if (eq(t, "end")) {
            p.pos += 1;
            ended = true;
            break;
        }
        if (eq(t, "subject") or eq(t, "such")) {
            p.pos += 1;
            if (!eq(p.take(), "to") and !eq(t, "such")) return error.InvalidLp;
            section = .rows;
            continue;
        }
        if (eq(t, "st") or eq(t, "s.t.")) {
            p.pos += 1;
            section = .rows;
            continue;
        }
        if (eq(t, "bounds")) {
            p.pos += 1;
            section = .bounds;
            continue;
        }
        if (eq(t, "binary") or eq(t, "binaries")) {
            p.pos += 1;
            section = .binary;
            continue;
        }
        if (eq(t, "general") or eq(t, "generals") or eq(t, "integer") or eq(t, "integers")) {
            p.pos += 1;
            section = .integer;
            continue;
        }
        switch (section) {
            .rows => {
                p.label();
                terms.clearRetainingCapacity();
                const saved = p.pos;
                var prefix: ?f64 = null;
                var prefix_op: []const u8 = "";
                const value = p.signedNumber() catch null;
                if (value != null and (eq(p.peek(), "<=") or eq(p.peek(), ">="))) {
                    prefix = value;
                    prefix_op = p.take();
                } else p.pos = saved;
                const offset = try p.expression(&terms);
                const op = p.take();
                if (!eq(op, "<=") and !eq(op, ">=") and !eq(op, "=")) return error.InvalidLp;
                var rhs = @import("certificate.zig").Sum{};
                rhs.add(try p.signedNumber(), 1);
                rhs.add(-offset, 1);
                const b = rhs.value() orelse return error.NumericOverflow;
                if (prefix) |v| {
                    if (!eq(prefix_op, op)) return error.InvalidLp;
                    var prefix_rhs = @import("certificate.zig").Sum{};
                    prefix_rhs.add(v, 1);
                    prefix_rhs.add(-offset, 1);
                    const bound = prefix_rhs.value() orelse return error.NumericOverflow;
                    _ = try p.m.addConstraint(terms.items, if (eq(op, "<=")) bound else b, if (eq(op, "<=")) b else bound);
                } else _ = try p.m.addConstraint(terms.items, if (eq(op, "<=")) -model.inf else b, if (eq(op, ">=")) model.inf else b);
            },
            .bounds => {
                const isnum = number(t) catch null;
                if (isnum != null or eq(t, "-") or eq(t, "+")) {
                    const lower = try p.signedNumber();
                    const op = p.take();
                    if (!eq(op, "<=") and !eq(op, ">=") and !eq(op, "=")) return error.InvalidLp;
                    const j = try variable(&p.m, &p.names, p.take());
                    const v = &p.m.variables.items[j];
                    if (eq(op, "<=")) v.lower = lower else if (eq(op, ">=")) v.upper = lower else {
                        v.lower = lower;
                        v.upper = lower;
                    }
                    if (eq(p.peek(), "<=") or eq(p.peek(), ">=")) {
                        const op2 = p.take();
                        const b = try p.signedNumber();
                        if (eq(op2, "<=")) v.upper = b else v.lower = b;
                    }
                } else {
                    const j = try variable(&p.m, &p.names, p.take());
                    const v = &p.m.variables.items[j];
                    const op = p.take();
                    if (eq(op, "free")) {
                        v.lower = -model.inf;
                        v.upper = model.inf;
                    } else {
                        const b = try p.signedNumber();
                        if (eq(op, "<=")) v.upper = b else if (eq(op, ">=")) v.lower = b else if (eq(op, "=")) {
                            v.lower = b;
                            v.upper = b;
                        } else return error.InvalidLp;
                    }
                }
            },
            .integer, .binary => {
                const j = try variable(&p.m, &p.names, p.take());
                p.m.variables.items[j].kind = if (section == .binary) .binary else .integer;
                if (section == .binary) {
                    p.m.variables.items[j].lower = 0;
                    p.m.variables.items[j].upper = 1;
                }
            },
        }
    }
    if (!ended or p.pos != p.tokens.items.len) return error.InvalidLp;
    return p.m;
}
pub fn parse(g: Allocator, text: []const u8, extension: []const u8) !model.Model {
    if (eq(extension, ".mps")) return parseMps(g, text);
    if (eq(extension, ".lp")) return parseLp(g, text);
    return error.UnsupportedFormat;
}
