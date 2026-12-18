//! A lone stream's prompt pass at the widest rows that fit the card: its scratch is allocated under a cap that leaves
const std = @import("std");
const mtp = @import("cuda_mtp.zig");
const prompt = @import("cuda_prompt.zig");
const Heads = @import("cuda_heads.zig").Heads;

/// What the load allocates after the pass's scratch, at a pass of `rows` rows: the shared round scores, DFlash2's
pub const After = struct {
    /// One stream's caches at the window (its sequence, DFlash2's ring, its images): no pass rows in them.
    seq: u64,
    window: usize,
    heads: Heads,
    /// The drafting head's ids (a stream's draft buffers), or null: no drafting streams.
    draft_n: ?usize,
    dflash: bool,
    dfly2: bool = false,
    dfly2_fitq: bool = false,
    logits: u64,

    pub fn bytes(a: After, rows: usize) u64 {
        var n: u64 = a.seq + a.logits;
        if (a.draft_n) |ids| n += if (a.dflash or a.dfly2) mtp.Draft.windowBytes(ids, a.heads) else mtp.Draft.bytes(a.window, ids, rows, a.heads);
        if (a.dflash) n += @import("dflash_load.zig").deviceBytes(rows);
        if (a.dfly2) {
            n += if (a.dfly2_fitq)
                @import("dfly2_qsa_fitq.zig").deviceBytesUpperBound(@import("dfly2_qsa.zig").MAX_BS)
            else
                @import("dfly2_qsa_load.zig").deviceBytes(@import("dfly2_qsa.zig").MAX_BS);
            if (@import("dfly2_qsa_config.zig").gqaSplitEnabled()) {
                n += @import("dfly2_qsa.zig").SPLIT_TOTAL_BYTES;
            }
        }
        return n;
    }
};

/// The rows to try, widest first: `start`, halved while above `busy`, then `busy` (at most 16).
pub fn candidates(start: usize, busy: usize, out: *[16]usize) []const usize {
    var n: usize = 0;
    var rows = start;
    while (rows > busy and n < out.len - 1) : (rows /= 2) {
        out[n] = rows;
        n += 1;
    }
    out[n] = busy;
    return out[0 .. n + 1];
}

/// The allocation cap for a pass's scratch: what the process holds plus the room, less what must follow it; null when
pub fn cap(held: u64, room: u64, after: u64) ?u64 {
    if (after >= room) return null;
    return held + (room - after);
}

pub const Fit = struct { rows: usize, shrunk: bool };

/// The widest of `candidates(start, busy)` whose scratch `trial.reserve(rows)` allocates under its cap (cap(held,
pub fn fit(trial: anytype, limits: anytype, start: usize, busy: usize, held: u64, room: u64, after: After, asked: bool) !Fit {
    var buf: [16]usize = undefined;
    for (candidates(start, busy, &buf)) |rows| {
        if (try tryRows(trial, limits, rows, cap(held, room, after.bytes(rows)))) return .{ .rows = rows, .shrunk = rows != start };
        if (asked) return error.FlashNextSoloChunkOverRoom;
    }
    if (try tryRows(trial, limits, busy, held + room)) return .{ .rows = busy, .shrunk = busy != start };
    return error.FlashNextPassOverRoom;
}

fn tryRows(trial: anytype, limits: anytype, rows: usize, limit: ?u64) !bool {
    const at = limit orelse return false;
    const previous = try limits.set(at);
    defer _ = limits.set(previous) catch unreachable;
    trial.reserve(rows) catch |err| {
        if (err != error.OutOfDeviceMemory) return err;
        try trial.drop();
        return false;
    };
    return true;
}

/// The engine's side of `fit`: its scratch and block scores for passes of `rows` rows over a `window`-token cache.
pub const Trial = struct {
    e: *prompt.Engine,
    window: usize,
    context: usize,

    pub fn reserve(t: Trial, rows: usize) !void {
        const r = @min(t.context, rows);
        _ = try t.e.reserve(r);
        _ = try t.e.reserveScores(t.window, r);
    }

    pub fn drop(t: Trial) !void {
        try t.e.dropScratch();
    }
};

/// The process's allocation cap (cuda.setAllocationLimit).
pub const Limits = struct {
    pub fn set(_: Limits, limit: ?u64) !?u64 {
        return @import("cuda").setAllocationLimit(limit);
    }
};

const testing = std.testing;

test "the rows tried: the solo pass halved down to the busy chunk, the busy chunk alone when they are equal" {
    var buf: [16]usize = undefined;
    try testing.expectEqualSlices(usize, &.{ 8192, 4096, 2048, 1536 }, candidates(8192, 1536, &buf));
    try testing.expectEqualSlices(usize, &.{ 16384, 8192, 4096, 2048, 1536 }, candidates(16384, 1536, &buf));
    try testing.expectEqualSlices(usize, &.{ 3000, 1536 }, candidates(3000, 1536, &buf));
    try testing.expectEqualSlices(usize, &.{1536}, candidates(1536, 1536, &buf));
    try testing.expectEqualSlices(usize, &.{ 2048, 1024, 512 }, candidates(2048, 512, &buf));
}

test "the scratch's cap leaves what follows it, and none when that alone fills the room" {
    try testing.expectEqual(@as(?u64, 100 + 30), cap(100, 50, 20));
    try testing.expectEqual(@as(?u64, null), cap(100, 50, 50));
    try testing.expectEqual(@as(?u64, null), cap(100, 50, 60));
}

test "what follows the scratch: one DFlash2 stream at the window, the drafter at a pass's taps, the round scores" {
    const window = 65536 + 32;
    const seq = prompt.seqBytes(window, .full) + @import("dflash.zig").ring_bytes;
    const a: After = .{ .seq = seq, .window = window, .heads = .full, .draft_n = prompt.vocabulary, .dflash = true, .logits = 64 * prompt.vocabulary * 2 };
    const want = seq + 64 * prompt.vocabulary * 2 + mtp.Draft.windowBytes(prompt.vocabulary, .full) + @import("dflash_load.zig").deviceBytes(8192);
    try testing.expectEqual(want, a.bytes(8192));
    // DFlash2's prompt taps grow with the pass; the MTP head's window buffers keep a pass's rows of streams
    try testing.expect(a.bytes(8192) > a.bytes(1536));
    const m: After = .{ .seq = prompt.seqBytes(window, .full), .window = window, .heads = .full, .draft_n = 32768, .dflash = false, .logits = 0 };
    try testing.expectEqual(mtp.Draft.bytes(window, 32768, 8192, .full) - mtp.Draft.bytes(window, 32768, 1536, .full), m.bytes(8192) - m.bytes(1536));
    const off: After = .{ .seq = 7, .window = window, .heads = .full, .draft_n = null, .dflash = false, .logits = 5 };
    try testing.expectEqual(@as(u64, 12), off.bytes(8192));
}

/// A scratch of `per_row` bytes a row that fails above the cap, as the driver's allocation limit does.
const FakeTrial = struct {
    per_row: u64,
    held: u64,
    limit: *?u64,
    got: ?usize = null,
    drops: usize = 0,

    pub fn reserve(t: *FakeTrial, rows: usize) !void {
        if (t.limit.*) |l| if (t.held + rows * t.per_row > l) return error.OutOfDeviceMemory;
        t.got = rows;
    }
    pub fn drop(t: *FakeTrial) !void {
        t.got = null;
        t.drops += 1;
    }
};

const FakeLimits = struct {
    limit: *?u64,
    pub fn set(l: FakeLimits, v: ?u64) !?u64 {
        const old = l.limit.*;
        l.limit.* = v;
        return old;
    }
};

test "the widest pass that fits beside what follows it; an asked width is refused, not narrowed; never a raw failure" {
    const after: After = .{ .seq = 1000, .window = 64, .heads = .full, .draft_n = null, .dflash = false, .logits = 0 };
    var limit: ?u64 = null;
    const lim: FakeLimits = .{ .limit = &limit };
    // 8192 rows at 1 B a row fits a room of 10,000 with 1,000 to follow it
    var t: FakeTrial = .{ .per_row = 1, .held = 0, .limit = &limit };
    try testing.expectEqual(Fit{ .rows = 8192, .shrunk = false }, try fit(&t, lim, 8192, 1536, 0, 10_000, after, false));
    try testing.expectEqual(@as(?u64, null), limit); // the cap is restored
    // a room of 6,000: 8192 fails, 4096 fits
    t = .{ .per_row = 1, .held = 0, .limit = &limit };
    try testing.expectEqual(Fit{ .rows = 4096, .shrunk = true }, try fit(&t, lim, 8192, 1536, 0, 6_000, after, false));
    try testing.expectEqual(@as(usize, 1), t.drops);
    // an explicit TF_FLASHNEXT_CHUNK_SOLO that does not fit is refused
    t = .{ .per_row = 1, .held = 0, .limit = &limit };
    try testing.expectError(error.FlashNextSoloChunkOverRoom, fit(&t, lim, 8192, 1536, 0, 6_000, after, true));
    // the busy chunk fits only without the stream: it loads, for the server's admission to refuse in words
    t = .{ .per_row = 1, .held = 0, .limit = &limit };
    try testing.expectEqual(Fit{ .rows = 1536, .shrunk = true }, try fit(&t, lim, 8192, 1536, 0, 2_000, after, false));
    // not even the busy chunk's scratch fits the room: a worded refusal
    t = .{ .per_row = 1, .held = 0, .limit = &limit };
    try testing.expectError(error.FlashNextPassOverRoom, fit(&t, lim, 8192, 1536, 0, 1_000, after, false));
    try testing.expectEqual(@as(?u64, null), limit);
}
