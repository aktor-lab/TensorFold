//! Flash Next prompt states for the shared prompt cache: one stream's caches after `at` tokens, on the device or host.

const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const wt = @import("cuda_prompt_wt.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const pages = @import("cuda_pages.zig");
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;

const index_row = wt.index_dim * 2;
const tail_bytes = wt.ple_tail_n * wt.wide * 2;
/// The MTP head's cache: its own layer, whole on every rank.
const head_heads: Heads = .full;

/// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
pub const ladder = .{ .tokens = 8192, .most = 4 };

/// One position's keys (or values) at heads `h` in the process's cache format: kv8's rows run at the whole layer.
fn kvRow(h: Heads) usize {
    return if (prompt.kv8) prompt.kvRowBytes() else h.kvRow();
}

/// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
pub fn shape(h: Heads) struct { linear: usize, attn: usize, conv: usize, state: usize, kv_row: u32, index_row: u32, ratio: u32, tail: usize } {
    return .{ .linear = h.linearLayers(), .attn = h.fullLayers(), .conv = sizes.convBytes(h), .state = sizes.stateBytes(h), .kv_row = @intCast(kvRow(h)), .index_row = index_row, .ratio = wt.index_ratio, .tail = wt.ple_tail_n * h.wide() * 2 };
}

/// One attention cache's first `at` key, value and indexer-key rows at heads `h`, and the pooled blocks they complete.
fn attnBytes(at: usize, h: Heads) usize {
    return at * (2 * kvRow(h) + index_row) + at / wt.index_ratio * index_row;
}

/// Device bytes a state at the model's heads `h` after `at` tokens takes: fixed DeltaNet pieces, attention by token.
pub fn bytes(at: usize, head: bool, h: Heads) usize {
    const own = h.linearLayers() * sizes.convBytes(h) + sizes.totalStateBytes(h) + h.fullLayers() * attnBytes(at, h) + wt.ple_tail_n * h.wide() * 2;
    return own + if (head) attnBytes(at, head_heads) else 0;
}

/// One kept state; `head`: holds the MTP head's cache too; `host`: in pinned host memory (snap_place), `buf` empty.
pub const Snap = struct {
    rank_id: u64 = 0,
    buf: cuda.DeviceBuffer,
    host: ?cuda.HostBuffer = null,
    at: usize,
    history: [2]i64,
    head: bool,
    /// The model's heads its pieces hold (the saved sequence's): a sequence of other heads cannot take it.
    heads: Heads = .full,
    /// The stream its copy was queued on and not waited for (a reply end's, saveIn with `wait` false): host readers
    queued: ?cuda.Stream = null,

    /// The state's bytes, wherever they sit.
    pub fn len(s: *const Snap) usize {
        return if (s.host) |h| h.bytes.len else s.buf.len;
    }

    /// Its copy landed: a queued one waited for (host readers call this before reading `host`).
    pub fn settled(s: *const Snap) !void {
        if (s.queued) |q| try q.synchronize();
    }
};

/// Where a kept state's pieces sit in its buffer (move's order) for a pass's marks (Hooks.marks): whole heads only.
pub const layout = struct {
    const conv_bytes = sizes.convBytes(.full);
    /// A linear layer's conv window and the n-gram tail, in bytes.
    pub const conv_size = conv_bytes;
    pub const tail_size = tail_bytes;
    /// Linear layer li's conv window.
    pub fn conv(li: usize) u64 {
        return li * conv_bytes;
    }
    /// Linear layer li's DeltaNet state.
    pub fn state(li: usize) u64 {
        return wt.linear_n * conv_bytes + sizes.stateOffsetLayer(.full, li);
    }
    /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
    pub fn tail(n: usize) u64 {
        return wt.linear_n * conv_bytes + sizes.totalStateBytes(.full) + wt.attn_n * attnBytes(n, .full);
    }
};

/// `n` bytes between a cache's device rows at `dev` and the state's copy at `off` (its device buffer or pinned host).
fn copy(stream: cuda.Stream, snap: *const Snap, off: u64, dev: u64, n: usize, way: Way) !void {
    const dr = stream.d;
    if (snap.host) |h| {
        const at = h.bytes[@intCast(off)..].ptr;
        if (way != .restore) return dr.check(dr.api.cuMemcpyDtoHAsync_v2(at, dev, n, stream.handle), "cuMemcpyDtoHAsync");
        return dr.check(dr.api.cuMemcpyHtoDAsync_v2(dev, at, n, stream.handle), "cuMemcpyHtoDAsync");
    }
    const dst, const src = if (way != .restore) .{ snap.buf.ptr + off, dev } else .{ dev, snap.buf.ptr + off };
    try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

const Way = enum { save, restore, rows };

/// A piece `move` copies: `layers` buffers of `n` bytes, rows of `row` bytes (0: whole) a `per`-position block each.
pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };

/// `move`'s pieces in order at `at` and the model's heads `h` (the disk image's at full): DeltaNet, attention, tail.
pub fn order(at: usize, head: bool, h: Heads) struct { p: [11]Piece, len: usize } {
    var o: [11]Piece = undefined;
    o[0] = .{ .layers = h.linearLayers(), .n = sizes.convBytes(h) };
    o[1] = .{ .layers = h.linearLayers(), .n = sizes.stateBytes(h) };
    o[2..6].* = attnOrder(h.fullLayers(), at, h);
    o[6] = .{ .layers = 1, .n = wt.ple_tail_n * h.wide() * 2 };
    if (head) o[7..11].* = attnOrder(1, at, head_heads);
    return .{ .p = o, .len = if (head) 11 else 7 };
}

/// An attention cache's pieces for `at` rows: complete pooled blocks only (the rest pool again as later rows land).
fn attnOrder(layers: usize, at: usize, h: Heads) [4]Piece {
    return .{
        .{ .layers = layers, .n = at * kvRow(h), .row = kvRow(h) },
        .{ .layers = layers, .n = at * kvRow(h), .row = kvRow(h) },
        .{ .layers = layers, .n = at * index_row, .row = index_row },
        .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
    };
}

/// Each piece of the sequence (and the head's cache, with `d`) to or from its place in `snap`'s copy; .rows: attention.
fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap, at: usize, way: Way) !void {
    var off: u64 = 0;
    const o = order(at, d != null, seq.heads);
    var bufs: [11][]cuda.DeviceBuffer = undefined;
    bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
    if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
    for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
        if (layers.len != p.layers) return error.SnapShape;
        for (layers, 0..) |b, layer| {
            const piece_n = if (pi == 1) sizes.stateBytesLayer(seq.heads, layer) else p.n;
            if (piece_n == 0) continue;
            if (way == .rows and (pi < 2 or pi == 6)) {
                off += piece_n;
                continue;
            }
            // the model's caches on the stream's pages; the head's too in a pool lane (the layer after the model's)
            const head = pi >= 7 and d != null and d.?.pg.pt != 0;
            if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                // the same bytes in the same order as a contiguous cache's, a run a page
                const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                const at_layer = if (head) wt.attn_n else layer;
                const row = pages.rowBytes(part);
                if (row != p.row) return error.SnapShape;
                const per = pages.rows(part, pg.tokens);
                const n = p.n / row;
                var r: usize = 0;
                while (r < n) {
                    const run = @min(per - r % per, n - r);
                    const at_row = pg.rowAt(at_layer, part, r);
                    try copy(stream, snap, off, at_row, run * row, way);
                    off += run * row;
                    r += run;
                }
                continue;
            };
            try copy(stream, snap, off, b.ptr, piece_n, way);
            off += piece_n;
        }
    }
    std.debug.assert(off == bytes(at, d != null, seq.heads));
}

/// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens, on the device.
pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
    return saveIn(gpa, driver, stream, seq, d, null, true);
}

/// `save` into pinned host memory `host` (the cache placed on the host, snap_place; at least the state's bytes, the
pub fn saveIn(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, host: ?cuda.HostBuffer, wait: bool) !*Snap {
    const at = seq.fed;
    if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
    const n = bytes(at, d != null, seq.heads);
    if (host) |h| if (h.bytes.len < n) return error.SnapShape;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = .{ .d = driver, .ptr = 0, .len = 0 }, .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .host = host };
    if (host == null) snap.buf = try cuda.DeviceBuffer.alloc(driver, n);
    errdefer if (host == null) snap.buf.free();
    errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
    try move(stream, seq, d, snap, at, .save);
    if (wait) try stream.synchronize() else snap.queued = stream;
    return snap;
}

/// A kept state for position `at` that a pass running past it fills (Hooks.marks); `finish` adds the attention rows.
pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads) !*Snap {
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytes(at, head, heads)), .at = at, .history = history, .head = head, .heads = heads };
    return snap;
}

/// After the pass ran past `snap.at`: the attention caches' first rows (and the head's) into `snap`, queued.
pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
    if (seq.fed < snap.at) return error.NotAtMark;
    if (d) |h| if (!snap.head or h.len < snap.at) return error.NotAtMark;
    try move(stream, seq, d, snap, snap.at, .rows);
}

/// `seq` (and the head's cache, with `d`) becomes `snap`'s state; refused before any copy when it cannot hold it.
pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
    if (snap.at > seq.cap) return error.SequenceTooShort;
    if (!snap.heads.eql(seq.heads)) return error.SnapShape;
    if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
    // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
    try move(stream, seq, d, snap, snap.at, .restore);
    try stream.synchronize();
    seq.history = snap.history;
    seq.fed = snap.at;
    if (d) |h| {
        h.reset();
        h.len = snap.at;
    }
}

pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
    if (release(gpa, stream, snap)) |h| {
        var b = h;
        b.free();
    }
}

/// `drop`, a host-placed state's pinned buffer handed back for reuse instead of freed (null: it was on the device).
pub fn release(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) ?cuda.HostBuffer {
    cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
    const host = snap.host;
    if (host == null) snap.buf.free();
    gpa.destroy(snap);
    return host;
}

/// The bytes of a state's copy that hold it (a reused host buffer may be longer).
pub fn used(snap: *const Snap) usize {
    return bytes(snap.at, snap.head, snap.heads);
}

test "a state's bytes: about 110 MiB of DeltaNet states and the n-gram tail, then 27 KiB a token" {
    try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
    // a complete block of 4 adds its pooled row
    try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
    // the head's cache is one more attention layer's rows
    try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
    try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
}

test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
    const h = Heads.half;
    try std.testing.expectEqual(@as(usize, 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4) + 9 * 4 * 2560 * 2), bytes(0, false, h));
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2)), bytes(1, false, h) - bytes(0, false, h));
    // the head's cache keeps its two KV heads beside the model's one
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2) + (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, h) - bytes(0, true, h));
    const o = order(8, true, h);
    try std.testing.expectEqual(@as(usize, 3 * 5120 * 2), o.p[0].n);
    try std.testing.expectEqual(@as(usize, 24 * 128 * 128 * 4), o.p[1].n);
    for (o.p[2..4]) |p| try std.testing.expectEqual(@as(usize, 512), p.row);
    for (o.p[7..9]) |p| try std.testing.expectEqual(@as(usize, 1024), p.row);
    var sum: usize = 0;
    for (o.p[0..o.len]) |p| sum += p.layers * p.n;
    try std.testing.expectEqual(bytes(8, true, h), sum);
}

test "a state of the whole layer restores into no sequence of half the heads, and the reverse" {
    var driver: cuda.Driver = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    for ([_][2]Heads{ .{ .full, .half }, .{ .half, .full } }) |pair| {
        const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = pair[0] };
        var seq: prompt.Seq = .{ .heads = pair[1], .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
        // refused before any copy: no driver call is made
        try std.testing.expectError(error.SnapShape, restore(stream, &seq, null, &kept));
        try std.testing.expectEqual(@as(usize, 0), seq.fed);
    }
}

test "--kv-cache fp8: a state's keys and values take 544 bytes a position and layer (512 codes, 16 fp16 scales)" {
    prompt.kv8 = true;
    defer prompt.kv8 = false;
    try std.testing.expectEqual(@as(usize, 544), prompt.kvRowBytes());
    try std.testing.expectEqual(@as(usize, 12 * (2 * 544 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
    try std.testing.expectEqual(@as(usize, 13 * (2 * 544 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
    // the disk image's key and value rows follow the format
    try std.testing.expectEqual(@as(u32, 544), shape(.full).kv_row);
    try std.testing.expectEqual(@as(usize, 544), order(1, false, .full).p[2].row);
}

test {
    _ = @import("cuda_paging_snap_test.zig");
}
