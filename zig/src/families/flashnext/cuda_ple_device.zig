//! Layer 2's n-gram rows built on the card (TF_FLASHNEXT_DEVICE_NGRAM; at two ranks each rank's own card reads the
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ple = @import("cuda_ple.zig");
const ple_fitq = @import("cuda_ple_fitq.zig");
const ple_shm = @import("cuda_ple_shm.zig");
const Side = @import("cuda_batch_side.zig").Side;

const Record = core.fitq.Record;

/// The switch: 1 (default) builds the rows on the card where it can (a FITQ table of int8row or exact BF16
pub const env = "TF_FLASHNEXT_DEVICE_NGRAM";

pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, env, true) catch true;
}

/// At two ranks both processes build their rows from one table: held `shm` (the default) it is one object a host that
pub fn holdNote(world: usize, g: *const ple.Ngram) void {
    if (world < 2) return;
    const t = g.fitq orelse return;
    if (t.shared == null and t.hold != .mapped) std.log.warn("flashnext: the n-gram table is held {s}={t} on each of the {d} rank processes: a copy a process, not one a host ({s}=shm shares it)", .{ ple_fitq.hold_env, t.hold, world, ple_fitq.hold_env });
}

/// fn_ngram::Tab field for field: the hash's constants and each shard's row bytes and fp16 scales on the device.
pub const Tab = extern struct {
    mult: [ple.max_n]i64 = @splat(0),
    sizes: [ple.max_heads]i64 = @splat(0),
    offsets: [ple.max_heads]i64 = @splat(0),
    starts: [ple.max_shards + 1]i64 = @splat(0),
    eos: i64 = 0,
    rows: [ple.max_shards]u64 = @splat(0),
    scale: [ple.max_shards]u64 = @splat(0),
    n: c_int = 0,
    per: c_int = 0,
    heads: c_int = 0,
    dh: c_int = 0,
    shards: c_int = 0,
    kind: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Tab) == 4200);
}

/// A record's rows as fn_ngram_rows reads them: 1 int8row, 2 exact BF16; null: not on the card
pub fn kindOf(r: *const Record) ?c_int {
    return switch (r.kind) {
        .int8row => 1,
        .exact => if (r.dtype == .bf16) 2 else null,
        else => null,
    };
}

fn rowBytes(r: *const Record) []const u8 {
    return switch (r.kind) {
        .int8row => r.parts.u8,
        else => r.parts.data,
    };
}

/// The device's table for hash `h` over `recs`, each part at `dev` + (its host address - `host`).
pub fn describe(h: *const ple.Hash, recs: []const Record, host: usize, dev: u64) !Tab {
    if (recs.len != h.shards or h.dh == 0 or h.dh % 32 != 0 or h.dh > 1024) return error.UnexpectedTensor;
    var t: Tab = .{
        .eos = h.eos,
        .n = @intCast(h.n),
        .per = @intCast(h.per),
        .heads = @intCast(h.heads),
        .dh = @intCast(h.dh),
        .shards = @intCast(h.shards),
        .kind = kindOf(&recs[0]) orelse return error.UnsupportedFitqRows,
    };
    @memcpy(t.mult[0..h.n], h.mult[0..h.n]);
    @memcpy(t.sizes[0..h.heads], h.sizes[0..h.heads]);
    @memcpy(t.offsets[0..h.heads], h.offsets[0..h.heads]);
    @memcpy(t.starts[0 .. h.shards + 1], h.starts[0 .. h.shards + 1]);
    for (recs, 0..) |*r, i| {
        const row: usize = switch (t.kind) {
            0 => h.dh * 3 / 4,
            1 => h.dh,
            else => h.dh * 2,
        };
        if (kindOf(r) != t.kind or r.shape[1] != h.dh) return error.UnsupportedFitqRows;
        const bytes = rowBytes(r);
        const n_rows: usize = @intCast(h.starts[i + 1] - h.starts[i]);
        if (bytes.len != n_rows * row or @intFromPtr(bytes.ptr) % 4 != 0 or @intFromPtr(bytes.ptr) < host) return error.UnexpectedTensor;
        t.rows[i] = dev + (@intFromPtr(bytes.ptr) - host);
        if (t.kind == 2) continue;
        const sc = r.parts.scale;
        if (sc.len != n_rows * 2 or @intFromPtr(sc.ptr) % 2 != 0 or @intFromPtr(sc.ptr) < host) return error.UnexpectedTensor;
        t.scale[i] = dev + (@intFromPtr(sc.ptr) - host);
    }
    return t;
}

/// The host addresses the records' row bytes and scales span: [lo, hi).
pub fn span(recs: []const Record) [2]usize {
    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    for (recs) |*r| for ([_][]const u8{ rowBytes(r), r.parts.scale }) |part| if (part.len > 0) {
        lo = @min(lo, @intFromPtr(part.ptr));
        hi = @max(hi, @intFromPtr(part.ptr) + part.len);
    };
    return .{ lo, hi };
}

/// Each row's n - 1 history ids into `out` [tokens.len * history.len], then `history` moved past `tokens`: what
pub fn histRows(history: []i64, tokens: []const u32, out: []i32) !void {
    const hn = history.len;
    if (hn == 0 or out.len != tokens.len * hn) return error.UnexpectedTensor;
    for (tokens, 0..) |token, i| {
        for (history, out[i * hn ..][0..hn]) |v, *o| o.* = std.math.cast(i32, v) orelse return error.UnexpectedTensor;
        std.mem.copyForwards(i64, history[0 .. hn - 1], history[1..]);
        history[hn - 1] = token;
    }
}

/// The table mapped for the card, its device copy of `Tab`, and the stream its kernel runs on beside layer 0.
pub const Table = struct {
    d: *const cuda.Driver,
    /// The registered range: the held copy itself (`anon`, `mlock`) or a read-write view of the shared object (`shm`).
    view: []align(std.heap.page_size_min) u8,
    /// `view` was mapped here (`shm`): unmapped after it is unregistered.
    own_view: bool,
    tab: cuda.DeviceBuffer,
    /// History ids a row takes (the hash's n - 1); heads and values a head (the launch's grid and block).
    hn: usize,
    heads: usize,
    dh: usize,
    side: Side,

    /// What the driver can register for the table's records: a read-write mapping of the pages they lie in, and the
    const Held = struct { view: []align(std.heap.page_size_min) u8, host: usize, own: bool };

    /// The shared object's records lie in a read-only mapping, and cuMemHostRegister refuses one without
    fn held(t: *ple_fitq.Table) !?Held {
        if (t.shared) |*s| return .{ .view = try s.writableView(), .host = @intFromPtr(s.data().ptr), .own = true };
        if (t.held) |h| return .{ .view = h, .host = @intFromPtr(h.ptr), .own = false };
        return null;
    }

    /// The table of `g` mapped for the card; null (logged) where the card cannot read it: not a FITQ table, a row
    pub fn open(d: *const cuda.Driver, io: std.Io, g: *const ple.Ngram) !?Table {
        const t = g.fitq orelse {
            std.log.info("flashnext: n-gram rows gathered on the host: a {t} table, not FITQ ({s})", .{ g.format, env });
            return null;
        };
        const recs = t.recs[0..t.shards];
        const first = kindOf(&recs[0]) orelse -1;
        for (recs) |*r| if ((kindOf(r) orelse -1) != first or first < 0) {
            std.log.info("flashnext: n-gram rows gathered on the host: {s} is a FITQ {t} record ({s} reads int8row or exact BF16 rows of one form)", .{ r.name, r.kind, env });
            return null;
        };
        if (g.hash.n - 1 != 2) return error.UnexpectedTensor; // Seq.history holds two ids
        const h = (try held(t)) orelse {
            std.log.info("flashnext: n-gram rows gathered on the host: the table is held {s}={t}, the model file's read-only mapping, which the card cannot map ({s})", .{ ple_fitq.hold_env, t.hold, env });
            return null;
        };
        errdefer if (h.own) ple_shm.releaseView(h.view);
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        const abi = cuda.abi;
        // the shared object's pages one process at a time (two ranks at once: one refused with INVALID_VALUE)
        if (t.shared) |*s| s.lockRegister();
        const reg = d.api.cuMemHostRegister_v2(h.view.ptr, h.view.len, abi.host_register_portable | abi.host_register_devicemap);
        if (t.shared) |*s| s.unlockRegister();
        d.check(reg, "cuMemHostRegister") catch |err| {
            std.log.warn("flashnext: n-gram rows gathered on the host: the driver refused to map the table's {d} bytes for the card ({t}; {s})", .{ h.view.len, err, env });
            if (h.own) ple_shm.releaseView(h.view);
            return null;
        };
        errdefer _ = d.api.cuMemHostUnregister(h.view.ptr);
        var dev: abi.DevicePtr = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&dev, h.view.ptr, 0), "cuMemHostGetDevicePointer");
        const tab = try describe(&g.hash, recs, h.host, dev);
        var buf = try cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&tab));
        errdefer buf.free();
        const side = try Side.init(d);
        const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
        std.log.info("flashnext: n-gram rows built on the card ({s}=1): the table's {d} bytes ({s}={t}) mapped for it in {d:.0} ms", .{ env, h.view.len, ple_fitq.hold_env, t.hold, ms });
        return .{ .d = d, .view = h.view, .own_view = h.own, .tab = buf, .hn = g.hash.n - 1, .heads = g.hash.heads, .dh = g.hash.dh, .side = side };
    }

    pub fn deinit(t: *Table) void {
        t.side.deinit();
        t.tab.free();
        _ = t.d.api.cuMemHostUnregister(t.view.ptr);
        if (t.own_view) ple_shm.releaseView(t.view);
        t.* = undefined;
    }

    /// fn_ngram_rows over `n` rows on the side stream, after everything `st` queued so far: rows of `ids` after
    pub fn fork(t: *const Table, f: cuda.Function, st: cuda.Stream, ids: u64, hist: u64, n: usize, emb: u64, xs: u64) !void {
        try t.side.fork.record(st);
        try t.side.stream.wait(t.side.fork);
        try launch(f, t.side.stream, t.tab.ptr, ids, hist, n, t.heads, t.dh, emb, xs);
        try t.side.join.record(t.side.stream);
    }

    pub fn join(t: *const Table, st: cuda.Stream) !void {
        try st.wait(t.side.join);
    }
};

/// fn_ngram_rows's launch: a block a (row, head), a thread a value.
pub fn launch(f: cuda.Function, st: cuda.Stream, tab: u64, ids: u64, hist: u64, n: usize, heads: usize, dh: usize, emb: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    a.add(tab);
    a.add(ids);
    a.add(hist);
    a.add(emb);
    a.add(xs);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(n), .y = @intCast(heads) }, .block = .{ .x = @intCast(dh) } }, st, &a);
}

test "FITQ n-gram rows on the card, histories: each row's ids are the history Ngram.rows hashes it after, moved the same" {
    const t = std.testing;
    var history = [2]i64{ 7, 248044 };
    var out: [8]i32 = undefined;
    try histRows(&history, &.{ 5, 9, 248044, 3 }, &out);
    try t.expectEqualSlices(i32, &.{ 7, 248044, 248044, 5, 5, 9, 9, 248044 }, &out);
    try t.expectEqual([2]i64{ 248044, 3 }, history);
    // a lane's rows continue its own history; a wrong size or an id past i32 is refused before anything moves
    try t.expectError(error.UnexpectedTensor, histRows(&history, &.{1}, out[0..3]));
    var wide = [2]i64{ 1 << 40, 0 };
    try t.expectError(error.UnexpectedTensor, histRows(&wide, &.{1}, out[0..2]));
}

test "FITQ n-gram rows on the card, table: Tab is fn_ngram::Tab's 4,200 bytes; describe maps each shard's parts, refuses others" {
    const t = std.testing;
    const h = try ple.Hash.init(.{ .vocab = 1000, .ngram = 3, .per = 2, .base = 50, .divisor = 8, .shards = 3, .seed = 1234, .eos = 1, .ple_dim = 128, .ple_index = 0 });
    var codes: [3][]u8 = undefined;
    var sc: [3][]u8 = undefined;
    var recs: [3]Record = undefined;
    var store: [1 << 16]u8 align(8) = undefined;
    var at: usize = 0;
    for (0..3) |i| {
        const rows: usize = @intCast(h.starts[i + 1] - h.starts[i]);
        codes[i] = store[at..][0 .. rows * 32];
        at += rows * 32;
        sc[i] = store[at..][0 .. rows * 2];
        at = std.mem.alignForward(usize, at + rows * 2, 8);
        var shape: [core.safetensors.max_rank]usize = @splat(1);
        shape[0] = rows;
        shape[1] = 32;
        recs[i] = .{ .name = "t", .kind = .int8row, .layer = 1, .role = "table", .rank = 2, .shape = shape, .parts = .{ .u8 = codes[i], .scale = sc[i] } };
    }
    const host = @intFromPtr(&store);
    const tab = try describe(&h, &recs, host, 0x7000_0000);
    try t.expectEqual(@as(c_int, 1), tab.kind);
    try t.expectEqual(@as(u64, 0x7000_0000), tab.rows[0]);
    try t.expectEqual(@as(u64, 0x7000_0000) + (@intFromPtr(sc[2].ptr) - host), tab.scale[2]);
    try t.expectEqual(h.starts[3], tab.starts[3]);
    try t.expectEqual(@as(c_int, 4), tab.heads);
    const range = span(&recs);
    try t.expectEqual(host, range[0]);
    try t.expectEqual(@intFromPtr(sc[2].ptr) + sc[2].len, range[1]);
    recs[1].kind = .packedrow;
    try t.expectError(error.UnsupportedFitqRows, describe(&h, &recs, host, 0));
}
