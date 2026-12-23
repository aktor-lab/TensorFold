//! The ranks' round frame without ranks: round trips of each kind, drafter blocks, taps rows, actions, every refusal.
const std = @import("std");
const f = @import("cuda_rank_round.zig");
const lockstep = @import("cuda_lockstep.zig");
const mtp = @import("cuda_mtp.zig");
const wt = @import("cuda_prompt_wt.zig");
const t = std.testing;

test "rank round frame: a decode round and 64 windows round trip in lane order, actions behind them" {
    var raw: [f.max_bytes]u8 = undefined;
    var ids: [f.max_lanes]u64 = undefined;
    var toks: [f.max_lanes][1]u32 = undefined;
    var rows: [f.max_lanes][]const u32 = undefined;
    for (0..f.max_lanes) |w| {
        ids[w] = 100 + w;
        toks[w] = .{@intCast(wt.vocab - 1 - w)};
        rows[w] = &toks[w];
    }
    const body = try f.encode(.decode, &ids, &rows, null, &.{}, f.max_lanes, &raw);
    try t.expectEqual(@as(usize, 8 + 16 * f.max_lanes + 4 * f.max_lanes), body.len);
    const acts = [_]lockstep.Action{.{ .cache = @backingInt(lockstep.Which.round), .op = .replay, .slot = 15 }};
    const whole = try f.withActions(&raw, body.len, &acts);
    const d = try f.decode(whole, f.max_rows);
    try t.expectEqual(f.Kind.decode, d.kind);
    var row: [mtp.max_rows]u32 = undefined;
    for (0..f.max_lanes) |w| {
        try t.expectEqual(ids[w], d.seqs[w]);
        try t.expectEqual(f.no_taps, d.taps[w]);
        try t.expectEqualSlices(u32, &toks[w], d.lane(w, &row));
        try t.expect(d.block(w) == null);
    }
    try t.expectEqualSlices(lockstep.Action, &acts, d.actionList());
    // windows of 1..2 rows, 2 * max_lanes rows in all
    var wins: [f.max_lanes][2]u32 = undefined;
    for (0..f.max_lanes) |w| {
        wins[w] = .{ @intCast(w), @intCast(wt.vocab - 1 - w) };
        rows[w] = &wins[w];
    }
    const many = try f.encode(.windows, &ids, &rows, null, &.{}, 2 * f.max_lanes, &raw);
    const m = try f.decode(many, 2 * f.max_lanes);
    try t.expectEqual(@as(usize, 0), m.n_actions);
    for (0..f.max_lanes) |w| try t.expectEqualSlices(u32, &wins[w], m.lane(w, &row));
}

test "rank round frame: taps rows ride with each lane; drafter blocks only in a drafter call's frame, up to 16 lanes" {
    var raw: [f.max_bytes]u8 = undefined;
    var blocks: [f.max_drafter_lanes]f.Block = undefined;
    var ids: [f.max_drafter_lanes]u64 = undefined;
    var taps: [f.max_drafter_lanes]u32 = undefined;
    var wins: [f.max_drafter_lanes][3]u32 = undefined;
    var rows: [f.max_drafter_lanes][]const u32 = undefined;
    const none: [f.max_drafter_lanes][]const u32 = @splat(&.{});
    for (0..f.max_drafter_lanes) |w| {
        blocks[w] = @splat(@intCast(w + 1));
        ids[w] = 7 + w;
        taps[w] = @intCast(3 * w);
        wins[w] = .{ 1, 2, @intCast(w) };
        rows[w] = &wins[w];
    }
    const body = try f.encode(.windows, &ids, &rows, &taps, &.{}, 64, &raw);
    const d = try f.decode(body, 64);
    for (0..f.max_drafter_lanes) |w| {
        try t.expectEqual(taps[w], d.taps[w]);
        try t.expect(d.block(w) == null);
    }
    // a lone window with its taps row
    const one = try f.encode(.window, &.{9}, &.{&.{ 4, 5 }}, &.{11}, &.{}, mtp.max_rows, &raw);
    const o = try f.decode(one, mtp.max_rows);
    try t.expectEqual(f.Kind.window, o.kind);
    try t.expectEqual(@as(u32, 11), o.taps[0]);
    // a drafter call: 16 lanes' blocks, no rows, no pass
    const call = try f.encode(.draft, &ids, &none, null, &blocks, 0, &raw);
    const c = try f.decode(call, f.max_rows);
    try t.expectEqual(f.Kind.draft, c.kind);
    for (0..f.max_drafter_lanes) |w| {
        try t.expectEqual(ids[w], c.seqs[w]);
        try t.expectEqualSlices(u8, &blocks[w], c.block(w).?);
    }
    // blocks in a pass's frame, a drafter call without blocks, with rows, with taps or with actions: refused
    try t.expectError(error.BadRankFrame, f.encode(.windows, &ids, &rows, &taps, &blocks, 64, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.draft, &ids, &none, null, &.{}, 0, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.draft, ids[0..1], rows[0..1], null, blocks[0..1], 64, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.draft, ids[0..1], none[0..1], taps[1..2], blocks[0..1], 0, &raw));
    const acts = [_]lockstep.Action{.{ .cache = @backingInt(lockstep.Which.shared), .op = .capture, .slot = 1 }};
    const short = try f.encode(.draft, ids[0..1], none[0..1], null, blocks[0..1], 0, &raw);
    try t.expectError(error.BadRankFrame, f.decode(try f.withActions(&raw, short.len, &acts), f.max_rows));
    // 17 lanes with blocks: past a block pass
    var more: [17]f.Block = @splat(@splat(0));
    var ids17: [17]u64 = undefined;
    const none17: [17][]const u32 = @splat(&.{});
    for (0..17) |w| ids17[w] = 50 + w;
    try t.expectError(error.BadRankFrame, f.encode(.draft, &ids17, &none17, null, &more, 0, &raw));
}

test "rank round frame: refused before any state moves" {
    var raw: [f.max_bytes]u8 = undefined;
    const good = try f.encode(.windows, &.{ 1, 2 }, &.{ &.{5}, &.{ 6, 7 } }, null, &.{}, 64, &raw);
    var copy: [f.max_bytes]u8 = undefined;
    @memcpy(copy[0..good.len], good);
    // a short frame, a ragged action tail, an unknown kind, a bad drafter flag, a row past the limit
    try t.expectError(error.BadRankFrame, f.decode(good[0 .. good.len - 4], 64));
    try t.expectError(error.BadRankFrame, f.decode(copy[0 .. good.len + 4], 64));
    try t.expectError(error.BadRankFrame, f.decode(good, 2));
    copy[0] = 9;
    try t.expectError(error.BadRankFrame, f.decode(copy[0..good.len], 64));
    copy[0] = good[0];
    copy[2] = 2;
    try t.expectError(error.BadRankFrame, f.decode(copy[0..good.len], 64));
    copy[2] = 0;
    // an action naming no cache, or an unknown op
    var acts = [_]lockstep.Action{.{ .cache = @backingInt(lockstep.Which.shared), .op = .capture, .slot = 1 }};
    const whole = try f.withActions(&copy, good.len, &acts);
    _ = try f.decode(whole, 64);
    copy[good.len] = 0;
    try t.expectError(error.BadRankFrame, f.decode(whole, 64));
    copy[good.len] = @backingInt(lockstep.Which.shared);
    copy[good.len + 1] = 9;
    try t.expectError(error.BadRankFrame, f.decode(whole, 64));
    // per kind: a decode row of two, a lone window of two lanes
    try t.expectError(error.BadRankFrame, f.encode(.decode, &.{1}, &.{&.{ 1, 2 }}, null, &.{}, 32, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.window, &.{ 1, 2 }, &.{ &.{1}, &.{2} }, null, &.{}, 32, &raw));
    // the total row bound: three windows of max_rows past a 64-row pass
    var wide: [mtp.max_rows]u32 = @splat(1);
    try t.expectError(error.BadRankFrame, f.encode(.windows, &.{ 1, 2, 3 }, &.{ &wide, &wide, &wide }, null, &.{}, 64, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.windows, &.{1}, &.{&.{}}, null, &.{}, 64, &raw));
    var too_wide: [mtp.max_rows + 1]u32 = @splat(1);
    try t.expectError(error.BadRankFrame, f.encode(.windows, &.{1}, &.{&too_wide}, null, &.{}, 64, &raw));
    try t.expectError(error.DuplicateRankSequence, f.encode(.decode, &.{ 4, 4 }, &.{ &.{1}, &.{1} }, null, &.{}, 32, &raw));
    try t.expectError(error.InvalidToken, f.encode(.decode, &.{1}, &.{&.{wt.vocab}}, null, &.{}, 32, &raw));
    try t.expectError(error.BadRankFrame, f.encode(.decode, &.{0}, &.{&.{1}}, null, &.{}, 32, &raw));
    var nine: [lockstep.max_actions + 1]lockstep.Action = @splat(.{ .cache = 1 });
    try t.expectError(error.BadRankFrame, f.withActions(&raw, 0, &nine));
}
