//! `--parallel N` with no `--context`: the window each of N streams gets is the longest the card's room holds.
const std = @import("std");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const Heads = @import("cuda_heads.zig").Heads;

/// The window's step: the longest fit is a multiple of it.
pub const step: usize = 1024;

/// Room kept back from the free memory the fit sees, for what the stream count still takes after it (the load's
pub const margin: u64 = 512 << 20;

/// What decides a stream's device bytes at one load: the heads this rank holds, the cache pages test, the drafting
pub const Plan = struct {
    heads: Heads,
    page_test: usize = 0,
    head: ?usize = null,
    dflash: bool = false,
    dfly2: bool = false,
    tp2_head: bool = false,
    chunk: usize,
    image_fixed: usize = 0,
    image_per_row: usize = 0,

    /// Device bytes one stream allocates with attention caches of `cap` positions: its caches (keys, values, indexer ke
    pub fn bytesAtCap(p: Plan, cap: usize) usize {
        var n = if (p.page_test == 0) prompt.seqBytes(cap, p.heads) else prompt.seqBytesPaged(cap, p.page_test, p.heads) catch return std.math.maxInt(usize) / 4096;
        if (p.head) |h| {
            // with DFlash2 or DFly2-QSA a drafting stream keeps the windows' buffers alone, none of the MTP head's cache
            n += if (p.dflash or p.dfly2) mtp.Draft.windowBytes(h, p.heads) else mtp.Draft.bytes(cap, h, p.chunk, p.heads);
        } else if (p.tp2_head) n += mtp.Draft.bytes(cap, 1, p.chunk, p.heads);
        if (p.dflash) n += @import("dflash.zig").ring_bytes;
        // DFly2-QSA holds zero persistent drafter KV (only 45 KiB last-committed hidden + 5x2051 QSA indices).
        if (p.dfly2) n += @import("dfly2_qsa_capture.zig").slot_bytes;
        return n;
    }

    /// Device bytes one stream allocates at a `context`-token window: its caches, its drafting buffers and ring, its im
    pub fn bytes(p: Plan, context: usize) usize {
        const window = @min(context + mtp.max_rows, prompt.max_tokens);
        return p.bytesAtCap(window) + p.image_fixed + p.image_per_row * context;
    }
};

/// The KV ledger's price of one request (`Loaded.per_request`): a position's bytes (keys, values, indexer keys, a quart
pub fn perRequest(p: Plan) @import("core").kv_pool.PerRequest {
    const zero = p.bytesAtCap(0);
    const token = (p.bytesAtCap(4) - zero) / 4;
    return .{
        .layout = .{
            .fixed_bytes = p.bytesAtCap(1) - token + p.image_fixed,
            .token_bytes = token + p.image_per_row,
            .page_tokens = 0,
            .snap_bytes = 0,
        },
        .lookahead = if (p.head == null and !p.tp2_head) 0 else @intCast(mtp.bufferRows()),
    };
}

/// The longest window (a multiple of `step`, at most `ceiling`) at which `streams` streams of `p.bytes(window)` fit in
pub fn fit(p: Plan, streams: usize, room: u64, ceiling: usize) ?usize {
    const left = room -| margin;
    var lo: usize = 0; // steps known to fit (0: none yet)
    var hi: usize = ceiling / step + 1; // the first count of steps known not to fit
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        const need = @as(u128, p.bytes(mid * step)) * streams;
        if (need <= left) lo = mid else hi = mid;
    }
    if (lo == 0) return null;
    return @min(lo * step, ceiling);
}

fn with8(kv8: bool) struct { was: bool } {
    const was = prompt.kv8;
    prompt.kv8 = kv8;
    return .{ .was = was };
}

test "the window is the longest multiple of 1,024 tokens that fits, and 1,024 more does not" {
    const t = std.testing;
    const p: Plan = .{ .heads = .half, .chunk = 1536 };
    const room: u64 = 20 << 30;
    for ([_]usize{ 1, 4, 16, 32 }) |users| {
        const got = fit(p, users, room, 262144).?;
        try t.expectEqual(@as(usize, 0), got % step);
        try t.expect(users * p.bytes(got) + margin <= room);
        try t.expect(got == 262144 or users * p.bytes(got + step) + margin > room);
    }
    // more users: a shorter window each; the model's window caps it; no room for one step: null
    try t.expect(fit(p, 32, room, 262144).? < fit(p, 16, room, 262144).?);
    try t.expectEqual(@as(?usize, 4096), fit(p, 1, 1 << 40, 4096));
    try t.expectEqual(@as(?usize, null), fit(p, 16, margin + 1000, 262144));
}

test "16 streams in 29.17 GiB room: the two-card 16-bit window matches or exceeds the planner budget" {
    const t = std.testing;
    const room: u64 = @intFromFloat(29.17 * (1 << 30));
    // DFlash2 at two cards: half heads, the drafter's window buffers and ring
    const p: Plan = .{ .heads = .half, .head = @import("cuda_prompt_wt.zig").vocab, .dflash = true, .chunk = 1536 };
    const bf = fit(p, 16, room, 262144).?;
    // the planner (tf-fitq-admit --tp2 --fit 16:dflash2) prices the drafting buffers at the whole layer's heads, ~0.07
    try t.expect(bf >= 104448 - 2048 and bf <= 112 * 1024);
}

test "8-bit caches at one card: a stream's bytes drop by the narrower keys and values, and the window grows" {
    const t = std.testing;
    const room: u64 = 12 << 30; // 4 streams: ~3 GiB each, under the model's window at either width
    const p: Plan = .{ .heads = .full, .chunk = 1536 };
    const saved = with8(false);
    defer prompt.kv8 = saved.was;
    const b16 = p.bytes(65536);
    const bf = fit(p, 4, room, 262144).?;
    prompt.kv8 = true;
    const b8 = p.bytes(65536);
    const k8 = fit(p, 4, room, 262144).?;
    // 12 attention layers, keys and values, 1,024 bytes a row at 16 bits and 544 at 8 (2 KV heads of 256, a scale a 32)
    try t.expectEqual(@as(usize, 12 * 2 * (1024 - 544) * (65536 + mtp.max_rows)), b16 - b8);
    try t.expect(k8 > bf);
}

test "a request's ledger price covers what its stream allocates at every cache size, at one rank and at two" {
    const wt = @import("cuda_prompt_wt.zig");
    const plans = [_]Plan{
        .{ .heads = .full, .chunk = 1536 },
        .{ .heads = .half, .chunk = 1536 },
        .{ .heads = .full, .chunk = 1536, .head = 32768 },
        .{ .heads = .half, .chunk = 1536, .head = 32768 },
        .{ .heads = .full, .chunk = 1536, .head = wt.vocab, .dflash = true },
        .{ .heads = .half, .chunk = 1536, .head = wt.vocab, .dflash = true },
        .{ .heads = .half, .chunk = 1536, .tp2_head = true },
        .{ .heads = .half, .chunk = 1536, .head = wt.vocab, .dflash = true, .image_fixed = 4096 * wt.dims * 2, .image_per_row = 16 },
    };
    for (plans) |p| {
        const price = perRequest(p);
        for ([_]usize{ 1, 2, 3, 4, 5, 33, 4096 + 32, 65536 + 31 }) |cap| {
            const asked = price.layout.fixed_bytes + price.layout.token_bytes * cap;
            const held = p.bytesAtCap(cap) + p.image_fixed + p.image_per_row * cap;
            try std.testing.expect(asked >= held);
            try std.testing.expect(asked - held < 4 * price.layout.token_bytes); // at most a pooled block's rounding
        }
    }
    // DFlash2 at the whole layer: 27,648 B a position of keys, values and indexer keys, 768 B of pooled blocks; at a ra
    const df = perRequest(plans[4]);
    try std.testing.expectEqual(@as(u64, 12 * (2 * 2 * 256 * 2 + 128 * 2) + 12 * 128 * 2 / 4), df.layout.token_bytes);
    try std.testing.expectEqual(@as(u32, 32), df.lookahead);
    const two = perRequest(plans[5]);
    try std.testing.expectEqual(@as(u64, 12 * (2 * 1 * 256 * 2 + 128 * 2) + 12 * 128 * 2 / 4), two.layout.token_bytes);
    try std.testing.expectEqual(@as(u32, 0), perRequest(plans[0]).lookahead);
}

test "Qwen4-35B-A3B auto-window accounts for image_fixed (2048 hidden) and image_per_row with fp8 KV + DFlash2" {
    const t = std.testing;
    const wt = @import("cuda_prompt_wt.zig");
    const saved = with8(true);
    defer prompt.kv8 = saved.was;
    const base: Plan = .{ .heads = .qwen4_moe, .chunk = 1536, .head = wt.vocab, .dflash = true };
    const vis: Plan = .{
        .heads = .qwen4_moe,
        .chunk = 1536,
        .head = wt.vocab,
        .dflash = true,
        .image_fixed = 4096 * Heads.qwen4_moe.hidden() * 2,
        .image_per_row = 16,
    };
    const room: u64 = 4 << 30;
    const w_base = fit(base, 4, room, 262144).?;
    const w_vis = fit(vis, 4, room, 262144).?;
    try t.expect(w_vis <= w_base);
    try t.expect(4 * vis.bytes(w_vis) + margin <= room);
    try t.expect(w_vis == 262144 or 4 * vis.bytes(w_vis + step) + margin > room);
    const price = perRequest(vis);
    for ([_]usize{ 1, 33, 4096, 65536 }) |cap| {
        const asked = price.layout.fixed_bytes + price.layout.token_bytes * cap;
        const held = vis.bytesAtCap(cap) + vis.image_fixed + vis.image_per_row * cap;
        try t.expect(asked >= held);
        try t.expect(asked - held < 4 * price.layout.token_bytes);
    }
}

test "DFly2-QSA zero persistent drafter KV saves ~40 MiB/stream vs DFlash2 and ~352 MiB/stream @ 256K vs MTP" {
    const t = std.testing;
    const wt = @import("cuda_prompt_wt.zig");
    const df_cap = @import("dfly2_qsa_capture.zig");
    const p_df2: Plan = .{ .heads = .qwen4_moe, .chunk = 1536, .head = wt.vocab, .dflash = true };
    const p_qsa: Plan = .{ .heads = .qwen4_moe, .chunk = 1536, .head = wt.vocab, .dfly2 = true };
    const p_mtp: Plan = .{ .heads = .qwen4_moe, .chunk = 1536, .head = wt.vocab };
    const b_df2 = p_df2.bytes(131072);
    const b_qsa = p_qsa.bytes(131072);
    const b_mtp = p_mtp.bytes(262144);
    const b_qsa_256k = p_qsa.bytes(262144);
    try t.expectEqual(@import("dflash.zig").ring_bytes - df_cap.slot_bytes, b_df2 - b_qsa);
    try t.expect(b_mtp > b_qsa_256k + (300 << 20));
    const price = perRequest(p_qsa);
    for ([_]usize{ 1, 33, 4096, 131072 }) |cap| {
        const asked = price.layout.fixed_bytes + price.layout.token_bytes * cap;
        const held = p_qsa.bytesAtCap(cap);
        try t.expect(asked >= held);
        try t.expect(asked - held < 4 * price.layout.token_bytes);
    }
}
