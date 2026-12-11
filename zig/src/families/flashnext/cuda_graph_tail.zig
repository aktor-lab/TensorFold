//! TF_FLASHNEXT_GRAPH_TAIL=1 (default on): a lone verify's tail copies, greedy row best, and pinned async DtoH inside its window graph.
const std = @import("std");
const cuda = @import("cuda");
const mtp = @import("cuda_mtp.zig");

/// Default on so Verify+Tail+Argmax+DtoH execute inside Graph #1; TF_FLASHNEXT_GRAPH_TAIL=0 restores eager tail.
pub fn on() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GRAPH_TAIL", true) catch true;
}

/// One device copy of `n` bytes (none when n is 0).
pub const Copy = struct { dst: u64 = 0, src: u64 = 0, n: usize = 0 };

/// Context-scoped pinned staging for Graph #1's async `d.best` download (`max_rows * 16` = 768 B).
const PinBest = struct {
    var ctx: cuda.abi.Context = null;
    var buf: ?cuda.HostBuffer = null;
    var dev_ptr: u64 = 0;
    var rows: usize = 0;

    fn currentCtx(d: *const cuda.Driver) ?cuda.abi.Context {
        var cur: cuda.abi.Context = null;
        if (d.api.cuCtxGetCurrent(&cur) != 0) return null;
        return cur;
    }

    pub fn acquire(d: *const cuda.Driver) ?[*]u8 {
        const cur = currentCtx(d) orelse return null;
        if (buf != null and ctx == cur) return buf.?.bytes.ptr;
        if (buf) |*old| old.free();
        buf = null;
        ctx = null;
        buf = cuda.HostBuffer.alloc(d, mtp.wide_rows * 16) catch return null;
        ctx = cur;
        return buf.?.bytes.ptr;
    }

    pub fn clear() void {
        dev_ptr = 0;
        rows = 0;
    }

    pub fn note(best_dev: u64, n_rows: usize) void {
        dev_ptr = best_dev;
        rows = n_rows;
    }

    pub fn take(best_dev: u64, n_rows: usize) ?[]const f32 {
        defer clear();
        if (buf == null or dev_ptr != best_dev or rows != n_rows or n_rows == 0 or n_rows > mtp.wide_rows) return null;
        const p: [*]const f32 = @ptrCast(@alignCast(buf.?.bytes.ptr));
        return p[0 .. 4 * n_rows];
    }
};

pub const acquirePinned = PinBest.acquire;
pub const clearPinned = PinBest.clear;
pub const notePinned = PinBest.note;
pub const takePinned = PinBest.take;

/// A verify's work around its pass, in its order: `before`, the pass, `after` (its src the pass's rows), the row best, and optional pinned async DtoH.
pub const Tail = struct {
    before: Copy = .{},
    after: Copy = .{},
    head: ?*const mtp.Head = null,
    scores: u64 = 0,
    vocab: usize = 0,
    rows: usize = 0,
    best: u64 = 0,
    best_dst: ?[*]u8 = null,

    /// The host values a graph of it holds, for the window key: zero where a part is absent.
    pub fn values(t: *const Tail) [8]u64 {
        const head_tag: u64 = if (t.head != null) (if (t.best_dst) |p| @intFromPtr(p) else 1) else 0;
        return .{ t.before.dst, t.before.src, t.before.n, t.after.dst, t.after.n, head_tag, t.scores, t.best };
    }

    pub fn first(t: *const Tail, s: cuda.Stream) !void {
        try copy(s, t.before);
    }

    /// `ple_nrow`: the pass's n-gram rows, the after copy's source.
    pub fn last(t: *const Tail, s: cuda.Stream, ple_nrow: u64) !void {
        var after = t.after;
        after.src = ple_nrow;
        try copy(s, after);
        if (t.head) |h| {
            try h.best(s, t.scores, t.vocab, t.vocab, t.rows, t.best);
            if (t.best_dst) |dst| {
                try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(dst, t.best, t.rows * 16, s.handle), "cuMemcpyDtoHAsync");
            }
        }
    }
};

fn copy(s: cuda.Stream, c: Copy) !void {
    if (c.n == 0) return;
    try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(c.dst, c.src, c.n, s.handle), "cuMemcpyDtoDAsync");
}

test "graph tail: the key values mark each absent part as zero and hold every buffer and size" {
    const none: Tail = .{};
    try std.testing.expectEqual(@as([8]u64, @splat(0)), none.values());
    const t: Tail = .{ .before = .{ .dst = 10, .src = 20, .n = 30 }, .after = .{ .dst = 40, .n = 50 }, .scores = 60, .best = 70 };
    try std.testing.expectEqual([8]u64{ 10, 20, 30, 40, 50, 0, 60, 70 }, t.values());
}

test {
    _ = @import("cuda_graph_tail_test.zig");
}
