//! The card budget tf-fitq-admit checks a file's weights against, from the engine's own arithmetic: a lab card's memory
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const seq = @import("cuda_seq_bytes.zig");
const fl = @import("cuda_fitq_load.zig");
const fb = @import("cuda_fitq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;
const Draft = @import("cuda_mtp_draft.zig").Draft;
const df = @import("dflash.zig");
const dflash_load = @import("dflash_load.zig");
const batch = @import("cuda_batch_state.zig");

const gib: f64 = 1 << 30;

/// Default CMP 170HX free memory once the CUDA context is up (override per card via Card.card_after_load).
pub const default_card_after_load: u64 = @intFromFloat(62.70 * gib);
pub const card_after_load: u64 = default_card_after_load;
pub const reserve: u64 = 2 << 30;
/// What the load holds beyond the weights, the MTP layer, the drafter and the buffers `loadBytes` counts: CUDA
pub const cuda_overhead: u64 = @intFromFloat(1.59 * gib);

/// The buffers the load allocates beside the weights (cuda_lanes_load): the pass scratch for `min(context, chunk)` rows
pub fn loadBytes(s: Serving, chunk: usize) u64 {
    const rows = @min(s.context, chunk);
    const window = @min(s.context + @import("cuda_mtp.zig").max_rows, wt.window);
    const scratch = batch.Scratch.bytes(rows, .{}); // sm_80: no clusters, the lane reduces (cuda_prompt reserve)
    const scores = @import("cuda_scratch_sizes.zig").scoreBytes(window, rows);
    const logits = @max(round_streams, @import("cuda_mtp.zig").round_rows) * wt.vocab * 2;
    const draws: u64 = if (s.drafting == .off) 0 else @import("cuda_draw_batch.zig").bytes;
    return scratch + scores + logits + draws;
}

/// A shared round's streams (cuda_lanes_load round_streams).
const round_streams = 64;

pub const Drafting = enum { off, mtp, dflash2 };

/// What the file is served with: streams, each stream's window (--context), and the drafting.
pub const Serving = struct { users: usize, context: usize, drafting: Drafting = .off };

/// A question for maxContext: how long each of `users` streams can be with `drafting`.
pub const Fit = struct { users: usize, drafting: Drafting = .off };

/// The scoring configuration the engine must load (16 x 16,384 and 7 x 40,960, drafting off): the default check.
pub const scoring = [_]Serving{ .{ .users = 16, .context = 16_384 }, .{ .users = 7, .context = 40_960 } };

/// One card, the tensor split's two cards (cuda_fitq_load.Split), or the 2-card ring with its first card-1 layer.
pub const Placement = union(enum) { one, tp2, ring: usize };

/// One card's side of a check: its weights, the MTP layer's, the drafter's, the load's buffers, its streams' caches,
pub const Card = struct {
    weights: u64 = 0,
    mtp: u64 = 0,
    drafter: u64 = 0,
    load: u64 = 0,
    streams: u64 = 0,
    card_after_load: u64 = default_card_after_load,

    /// The weights' room: the card after load, less the reserve, the CUDA overhead, the load's buffers, the streams
    pub fn limit(c: Card) i64 {
        const fixed: i64 = @as(i64, @intCast(c.card_after_load)) - @as(i64, @intCast(reserve + cuda_overhead));
        return fixed - @as(i64, @intCast(c.load + c.streams + c.drafter + c.mtp));
    }

    pub fn over(c: Card) bool {
        return @as(i64, @intCast(c.weights)) > c.limit();
    }
};

/// The decoder layer `name` belongs to (`...layers.N.`), else null: the ends and the drafting head.
fn layerOf(name: []const u8) ?usize {
    if (isMtp(name)) return null;
    const at = std.mem.indexOf(u8, name, "layers.") orelse return null;
    const rest = name[at + "layers.".len ..];
    const end = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..end], 10) catch null;
}

fn isMtp(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "mtp.") or std.mem.startsWith(u8, name, fl.mtp_root ++ ".");
}

fn cardOf(p: Placement, layer: ?usize) usize {
    return switch (p) {
        .one, .tp2 => 0,
        .ring => |split| if (layer) |l| @intFromBool(l >= split) else 0,
    };
}

/// The cards placement `p` uses.
pub fn cardCount(p: Placement) usize {
    return if (p == .one) 1 else 2;
}

/// Whether `card` holds the drafting (the MTP layer, DFlash2's drafter and the per-stream drafting buffers): card 0,
fn drafts(p: Placement, card: usize) bool {
    return card == 0 or p == .tp2;
}

/// One stream's caches on `card`: the DeltaNet windows and states and the attention caches of its layers (half the
fn streamBytes(p: Placement, card: usize, s: Serving, chunk: usize) u64 {
    const window = @min(s.context + @import("cuda_mtp.zig").max_rows, wt.window); // the load's window (cuda_lanes_load)
    const h: Heads = if (p == .tp2) .half else .full;
    var n: u64 = 0;
    for (0..wt.layers_n) |l| {
        if (cardOf(p, l) != card and p != .tp2) continue;
        n += if (wt.linearLayer(l))
            seq.convBytes(h) + seq.stateBytesLayer(h, wt.linearIndex(l))
        else
            2 * seq.kvBytes(window, h) + seq.indexBytes(window) + seq.pooledBytes(window);
        if (l == wt.ple_layer) n += wt.ple_tail_n * wt.wide * 2;
    }
    // drafting streams keep the windows' buffers; the MTP head's cache with it only when it drafts (cuda_lanes_load);
    if (drafts(p, card)) switch (s.drafting) {
        .off => {},
        .mtp => n += Draft.bytes(window, wt.vocab, chunk, .full),
        .dflash2 => n += Draft.windowBytes(wt.vocab, .full) + df.ring_bytes,
    };
    return n;
}

/// Every card's side of serving `records` as `s` on `p` (prompt passes of `chunk` rows); the cards used.
pub fn cards(records: []const core.fitq.Record, s: Serving, p: Placement, chunk: usize, out: *[2]Card) usize {
    return cardsBudget(records, s, p, chunk, default_card_after_load, out);
}

/// Every card's side of serving `records` against `vram_after_load` bytes of free VRAM per card after context load.
pub fn cardsBudget(records: []const core.fitq.Record, s: Serving, p: Placement, chunk: usize, vram_after_load: u64, out: *[2]Card) usize {
    out.* = .{ .{ .card_after_load = vram_after_load }, .{ .card_after_load = vram_after_load } };
    const n = cardCount(p);
    for (records) |r| {
        var b: u64 = 0;
        for (r.refs) |ref| b += ref.nbytes;
        if (isMtp(r.name)) {
            // the MTP layer is on the card only when it drafts (DFlash2 keeps only its draws: no weights)
            if (s.drafting == .mtp) for (out[0..n], 0..) |*c, i| if (drafts(p, i)) {
                c.mtp += b;
            };
            continue;
        }
        if (wt.hostOnly(r.name)) continue;
        if (p == .tp2) {
            // each card its experts, its rows of the cut records, the rest whole (cuda_fitq_bytes.headerRankBytes)
            for (out[0..n], 0..) |*c, i| c.weights += switch (fb.shareOf(r.name, n, i)) {
                .whole => b,
                .part => b / n,
                .none => 0,
            };
        } else out[cardOf(p, layerOf(r.name))].weights += b;
    }
    for (out[0..n], 0..) |*c, i| {
        if (s.drafting == .dflash2 and drafts(p, i)) c.drafter = dflash_load.deviceBytes(chunk);
        c.streams = s.users * streamBytes(p, i, s, chunk);
        // every card runs the passes; the head's draws are with the drafting
        c.load = loadBytes(if (drafts(p, i)) s else .{ .users = s.users, .context = s.context }, chunk);
    }
    return n;
}

/// The longest context (a multiple of `step` tokens, at most the model's window) each of `users` streams can hold with
pub fn maxContext(records: []const core.fitq.Record, users: usize, drafting: Drafting, p: Placement, chunk: usize) usize {
    return maxContextBudget(records, users, drafting, p, chunk, default_card_after_load);
}

/// Longest context per stream against `vram_after_load` bytes of free VRAM per card after context load.
pub fn maxContextBudget(records: []const core.fitq.Record, users: usize, drafting: Drafting, p: Placement, chunk: usize, vram_after_load: u64) usize {
    const step = 256;
    var lo: usize = 0; // fits (0: nothing found yet)
    var hi: usize = wt.window / step + 1; // first count of steps known not to fit
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        var cs: [2]Card = undefined;
        const n = cardsBudget(records, .{ .users = users, .context = @min(mid * step, wt.window), .drafting = drafting }, p, chunk, vram_after_load, &cs);
        const over = for (cs[0..n]) |c| {
            if (c.over()) break true;
        } else false;
        if (over) hi = mid else lo = mid;
    }
    return @min(lo * step, wt.window);
}

/// One line a card: its weights against its limit and what the limit is made of, in GiB.
pub fn print(out: *std.Io.Writer, s: Serving, card: usize, c: Card) !void {
    const g = struct {
        fn f(v: anytype) f64 {
            return @as(f64, @floatFromInt(v)) / gib;
        }
    }.f;
    try out.print("{s} card {d}, {d} x {d} tokens, drafting {s}: weights {d:.2} GiB vs limit {d:.2} GiB ({d:.2} after load - 2.0 reserve - {d:.2} CUDA - load buffers {d:.2} - streams {d:.2} - MTP layer {d:.2} - drafter {d:.2})\n", .{
        if (c.over()) "REFUSED" else "fits", card, s.users, s.context, @tagName(s.drafting), g(c.weights), g(c.limit()), g(c.card_after_load), g(cuda_overhead), g(c.load), g(c.streams), g(c.mtp), g(c.drafter),
    });
}

/// `--serve USERSxCONTEXT[:off|mtp|dflash2]`, e.g. 16x16384:dflash2.
pub fn parseServing(text: []const u8) !Serving {
    const colon = std.mem.indexOfScalar(u8, text, ':');
    const shape = if (colon) |c| text[0..c] else text;
    const x = std.mem.indexOfScalar(u8, shape, 'x') orelse return error.InvalidCharacter;
    const users = try std.fmt.parseInt(usize, shape[0..x], 10);
    const context = try std.fmt.parseInt(usize, shape[x + 1 ..], 10);
    if (users == 0 or context == 0 or context > wt.window) return error.Overflow;
    const drafting = if (colon) |c| std.meta.stringToEnum(Drafting, text[c + 1 ..]) orelse return error.InvalidCharacter else .off;
    return .{ .users = users, .context = context, .drafting = drafting };
}

/// `--fit USERS[:off|mtp|dflash2]`, e.g. 16:dflash2.
pub fn parseFit(text: []const u8) !Fit {
    const colon = std.mem.indexOfScalar(u8, text, ':');
    const users = try std.fmt.parseInt(usize, if (colon) |c| text[0..c] else text, 10);
    if (users == 0) return error.Overflow;
    const drafting = if (colon) |c| std.meta.stringToEnum(Drafting, text[c + 1 ..]) orelse return error.InvalidCharacter else .off;
    return .{ .users = users, .drafting = drafting };
}

test "the card budget: the scoring configuration's limit near the old 50 GiB, drafting and the ring by the engine's sums" {
    const t = std.testing;
    try t.expectEqual(Serving{ .users = 16, .context = 16_384, .drafting = .dflash2 }, try parseServing("16x16384:dflash2"));
    try t.expectEqual(Serving{ .users = 7, .context = 40_960 }, try parseServing("7x40960"));
    try t.expectError(error.InvalidCharacter, parseServing("16x4096:eagle"));
    var c: [2]Card = undefined;
    const chunk = batch.default_chunk;
    for (scoring) |s| {
        _ = cards(&.{}, s, .one, chunk, &c);
        const lim = @as(f64, @floatFromInt(c[0].limit())) / gib;
        try t.expect(lim > 45 and lim < 55); // the rounded 50 GiB this replaces
    }
    // drafting only lowers the limit: MTP's window buffers and head cache; DFlash2's window buffers, rings and drafter
    _ = cards(&.{}, .{ .users = 16, .context = 4096 }, .one, chunk, &c);
    const off = c[0].limit();
    _ = cards(&.{}, .{ .users = 16, .context = 4096, .drafting = .mtp }, .one, chunk, &c);
    const mtp = c[0].limit();
    _ = cards(&.{}, .{ .users = 16, .context = 4096, .drafting = .dflash2 }, .one, chunk, &c);
    const dflash2 = c[0].limit();
    try t.expect(mtp < off and dflash2 < off);
    const draws = @import("cuda_draw_batch.zig").bytes; // the head's draws: on the card whenever it drafts
    try t.expectEqual(16 * (Draft.windowBytes(wt.vocab, .full) + df.ring_bytes) + dflash_load.deviceBytes(chunk) + draws, @as(u64, @intCast(off - dflash2)));
    try t.expectEqual(16 * Draft.bytes(4096 + @import("cuda_mtp.zig").max_rows, wt.vocab, chunk, .full) + draws, @as(u64, @intCast(off - mtp)));
    // the ring: both cards' streams together are one card's
    const s: Serving = .{ .users = 8, .context = 16_384 };
    try t.expectEqual(@as(usize, 2), cards(&.{}, s, .{ .ring = 23 }, chunk, &c));
    const both = c[0].streams + c[1].streams;
    _ = cards(&.{}, s, .one, chunk, &c);
    try t.expectEqual(c[0].streams, both);
}

test "the tensor split: each card its rank's records and half of every stream's caches, the drafting on both" {
    const t = std.testing;
    const chunk = batch.default_chunk;
    const names = [_][]const u8{
        "model.language_model.layers.0.mlp.experts.4.down",
        "model.language_model.layers.0.mlp.experts.5.down",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "lm_head.weight",
        "mtp.fc.weight",
    };
    const sizes = [names.len]u64{ 1000, 600, 400, 300, 80, 7 };
    var refs: [names.len][1]core.fitq.PartRef = undefined;
    var recs: [names.len]core.fitq.Record = undefined;
    for (names, sizes, &refs, &recs) |name, n, *ref, *r| {
        ref.* = .{.{ .name = "data", .offset = 0, .nbytes = n }};
        r.* = .{ .name = name, .kind = .exact, .layer = -1, .role = "", .rank = 1, .shape = @splat(1), .refs = ref };
    }
    var c: [2]Card = undefined;
    try t.expectEqual(@as(usize, 2), cards(&recs, .{ .users = 8, .context = 8192, .drafting = .mtp }, .tp2, chunk, &c));
    try t.expectEqual(@as(u64, 1000 + 200 + 300 + 40), c[0].weights);
    try t.expectEqual(@as(u64, 600 + 200 + 300 + 40), c[1].weights);
    try t.expectEqual([2]u64{ 7, 7 }, [2]u64{ c[0].mtp, c[1].mtp });
    const s: Serving = .{ .users = 8, .context = 8192, .drafting = .dflash2 };
    _ = cards(&.{}, s, .tp2, chunk, &c);
    try t.expectEqual(c[0].streams, c[1].streams);
    try t.expectEqual(c[0].drafter, c[1].drafter);
    try t.expect(c[1].drafter > 0);
    var one: [2]Card = undefined;
    _ = cards(&.{}, s, .one, chunk, &one);
    // a stream's caches less half of every DeltaNet state and KV head (the indexer keys, n-gram tail and drafting whole
    const window = s.context + @import("cuda_mtp.zig").max_rows;
    const saved = wt.linear_n * (seq.convBytes(.full) - seq.convBytes(.half) + seq.stateBytes(.full) - seq.stateBytes(.half)) + wt.attn_n * 2 * (seq.kvBytes(window, .full) - seq.kvBytes(window, .half));
    try t.expectEqual(one[0].streams - c[0].streams, s.users * saved);
    // so each card serves longer streams than one card: the longest that fits, and 256 tokens more does not
    for ([_]usize{ 1, 8, 16 }) |users| {
        const solo = maxContext(&.{}, users, .off, .one, chunk);
        const split = maxContext(&.{}, users, .off, .tp2, chunk);
        try t.expect(split >= solo and split > 0);
        if (split < wt.window) {
            _ = cards(&.{}, .{ .users = users, .context = split + 256 }, .tp2, chunk, &c);
            try t.expect(c[0].over());
        }
        _ = cards(&.{}, .{ .users = users, .context = split }, .tp2, chunk, &c);
        try t.expect(!c[0].over() and !c[1].over());
    }
    try t.expectEqual(Fit{ .users = 16, .drafting = .dflash2 }, try parseFit("16:dflash2"));
    try t.expectError(error.Overflow, parseFit("0"));
}

test "records go to the card of their layer; the MTP layer counts only when it drafts" {
    const t = std.testing;
    const recs = [_]core.fitq.Record{
        .{ .name = "model.language_model.layers.3.mlp.down.weight", .kind = .exact, .layer = 3, .role = "", .rank = 1, .shape = @splat(1), .refs = &.{.{ .name = "data", .offset = 0, .nbytes = 100 }} },
        .{ .name = "model.language_model.layers.30.mlp.down.weight", .kind = .exact, .layer = 30, .role = "", .rank = 1, .shape = @splat(1), .refs = &.{.{ .name = "data", .offset = 0, .nbytes = 200 }} },
        .{ .name = "lm_head.weight", .kind = .exact, .layer = -1, .role = "", .rank = 1, .shape = @splat(1), .refs = &.{.{ .name = "data", .offset = 0, .nbytes = 50 }} },
        .{ .name = "mtp.fc.weight", .kind = .exact, .layer = -1, .role = "", .rank = 1, .shape = @splat(1), .refs = &.{.{ .name = "data", .offset = 0, .nbytes = 7 }} },
    };
    var c: [2]Card = undefined;
    _ = cards(&recs, .{ .users = 1, .context = 64 }, .{ .ring = 23 }, batch.default_chunk, &c);
    try t.expectEqual(@as(u64, 150), c[0].weights);
    try t.expectEqual(@as(u64, 200), c[1].weights);
    try t.expectEqual(@as(u64, 0), c[0].mtp);
    _ = cards(&recs, .{ .users = 1, .context = 64, .drafting = .mtp }, .one, batch.default_chunk, &c);
    try t.expectEqual(@as(u64, 350), c[0].weights);
    try t.expectEqual(@as(u64, 7), c[0].mtp);
    _ = cards(&recs, .{ .users = 1, .context = 64, .drafting = .dflash2 }, .one, batch.default_chunk, &c);
    try t.expectEqual(@as(u64, 0), c[0].mtp);
}

test "the check's verdict matches the engine across two checkpoint sizes on one card, 12/14/16 x 4096, every drafting" {
    // Reference room at load on a 64 GB sm_80 card across two checkpoint sizes (-0.03 GiB for 128-row logits).
    const Case = struct { weights: u64, drafting: Drafting, room: f64 };
    const compact_ckpt: u64 = 51_444_567_712;
    const larger_ckpt: u64 = 53_725_220_512;
    const cases = [_]Case{
        .{ .weights = compact_ckpt, .drafting = .off, .room = 10.20 },
        .{ .weights = compact_ckpt, .drafting = .mtp, .room = 9.12 },
        .{ .weights = compact_ckpt, .drafting = .dflash2, .room = 9.01 },
        .{ .weights = larger_ckpt, .drafting = .off, .room = 8.20 },
        .{ .weights = larger_ckpt, .drafting = .mtp, .room = 6.87 },
        .{ .weights = larger_ckpt, .drafting = .dflash2, .room = 7.01 },
    };
    const mtp_layer: u64 = @intFromFloat(1.22 * gib);
    for (cases) |k| for ([_]usize{ 12, 14, 16 }) |users| {
        var c: [2]Card = undefined;
        _ = cards(&.{}, .{ .users = users, .context = 4096, .drafting = k.drafting }, .one, 1536, &c);
        c[0].weights = k.weights;
        if (k.drafting == .mtp) c[0].mtp = mtp_layer;
        const room = @as(f64, @floatFromInt(c[0].limit() + @as(i64, @intCast(c[0].streams)) - @as(i64, @intCast(k.weights)))) / gib;
        try std.testing.expect(room <= k.room + 0.01 and room >= k.room - 0.2); // never more room than the engine's
        const engine_fits = @as(f64, @floatFromInt(c[0].streams)) / gib <= k.room;
        try std.testing.expectEqual(engine_fits, !c[0].over());
    };
}

test "parameterized card_after_load: 24 GiB consumer card (23.0 GiB after load) and default 62.70 GiB" {
    const t = std.testing;
    const chunk = batch.default_chunk;
    const vram_23g: u64 = @intFromFloat(23.0 * gib);
    const sv: Serving = .{ .users = 2, .context = 4096 };
    var def: [2]Card = undefined;
    var cons: [2]Card = undefined;
    _ = cards(&.{}, sv, .one, chunk, &def);
    _ = cardsBudget(&.{}, sv, .one, chunk, vram_23g, &cons);
    try t.expectEqual(default_card_after_load, def[0].card_after_load);
    try t.expectEqual(vram_23g, cons[0].card_after_load);
    try t.expectEqual(@as(i64, @intCast(default_card_after_load - vram_23g)), def[0].limit() - cons[0].limit());

    // Headroom check on 23.0 GiB card: weights below limit fit; planted weights above limit are refused.
    try t.expect(cons[0].limit() > 0);
    const lim: u64 = @intCast(cons[0].limit());
    cons[0].weights = lim;
    try t.expect(!cons[0].over());
    cons[0].weights = lim + 1;
    try t.expect(cons[0].over());

    // maxContextBudget honors the 23.0 GiB budget and prints the actual card VRAM.
    const ctx_23 = maxContextBudget(&.{}, 4, .off, .one, chunk, vram_23g);
    const ctx_def = maxContext(&.{}, 4, .off, .one, chunk);
    try t.expect(ctx_23 > 0 and ctx_23 < ctx_def);
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try print(&out.writer, sv, 0, cons[0]);
    try t.expect(std.mem.indexOf(u8, out.written(), "23.00 after load") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "62.70 after load") == null);

    // Small VRAM below reserve + cuda_overhead yields negative limit without integer underflow.
    const tiny: Card = .{ .card_after_load = 1 << 30 };
    try t.expect(tiny.limit() < 0 and tiny.over());
}
