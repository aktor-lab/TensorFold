//! A shared pass's lanes: what a lane may hold, what its rollback may keep, and attention in one launch a kernel.
const std = @import("std");
const cuda = @import("cuda");
const state = @import("cuda_batch_state.zig");
const glue = @import("cuda_glue.zig");
const wt = @import("cuda_prompt_wt.zig");

const Keep = state.Keep;
const HcKeep = state.HcKeep;
const LayerKeep = state.LayerKeep;
const Lane = state.Lane;
const att_rows = state.att_rows;
const lanes_n = state.attn_lanes;

/// Lanes whose rows add up to `n`, each window within its cache and the attention block, keeping a rollback at most.
pub fn checkLanes(lanes: []const Lane, n: usize) error{UnexpectedTensor}!void {
    try checkLanesBound(lanes, n, false);
}

/// Staged verify lanes whose real rows total at most bucket-padded `n`.
pub fn checkLanesPadded(lanes: []const Lane, n: usize) error{UnexpectedTensor}!void {
    try checkLanesBound(lanes, n, true);
}

fn checkLanesBound(lanes: []const Lane, n: usize, allow_pad: bool) error{UnexpectedTensor}!void {
    var total: usize = 0;
    for (lanes) |l| {
        if (l.rows == 0 or l.rows > att_rows or l.pos + l.rows > l.seq.cap) return error.UnexpectedTensor;
        if (l.keep) |kp| if (!rollbackOnly(kp)) return error.UnexpectedTensor;
        total += l.rows;
    }
    if (if (allow_pad) total > n else total != n) return error.UnexpectedTensor;
}

/// Prompt lanes (Pass.prompt_lanes): several streams' chunks, each within its cache, one stream's rows after another's,
pub fn checkPromptLanes(lanes: []const Lane, n: usize) error{UnexpectedTensor}!void {
    var total: usize = 0;
    for (lanes) |l| {
        if (l.rows == 0 or l.pos + l.rows > l.seq.cap or l.keep != null) return error.UnexpectedTensor;
        total += l.rows;
    }
    if (total != n) return error.UnexpectedTensor;
}

/// The 16-byte position slots a lane's rows take: one a block of att_rows rows (a round's one-row lane: one).
pub fn slots(rows: usize) usize {
    return cdiv(rows, att_rows);
}

/// A drafted window's rollback (the DeltaNet rows, history and end states alone), not a training pass's tensors.
pub fn rollbackOnly(k: *const Keep) bool {
    if (!std.meta.eql(k.mixer, HcKeep{})) return false;
    for (k.layers) |lk| {
        var rest = lk;
        rest.proj = 0;
        rest.hist = 0;
        rest.state_out = 0;
        rest.log = 0;
        rest.log_ctl = 0;
        if (!std.meta.eql(rest, LayerKeep{})) return false;
    }
    return true;
}

/// TF_FLASHNEXT_ATTN_LANES: a shared round's attention in one launch for every lane; unset: on unless `ranked`.
pub fn attnLanesOn(asked: ?bool, ranked: bool) bool {
    return asked orelse !ranked;
}

fn attnLanesEnv() ?bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(?bool, "TF_FLASHNEXT_ATTN_LANES", null) catch null;
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Layer `ai`'s cache addresses for lane `i` in a lane table.
pub fn putCaches(tab: []u8, ai: usize, i: usize, kc: u64, vc: u64, ikc: u64, pooled: u64) void {
    const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..state.lanes_ptrs]));
    ptrs[(ai * lanes_n + i) * 4 ..][0..4].* = .{ kc, vc, ikc, pooled };
}

/// Lane `i`'s position, rows and first round row in a lane table.
pub fn putLane(tab: []u8, i: usize, row0: usize, pos: usize, rows: usize) void {
    const ints: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[state.lanes_ptrs..]));
    ints[i] = @as(i32, @intCast(pos)) - @as(i32, @intCast(row0));
    ints[lanes_n + i] = @intCast(pos);
    ints[2 * lanes_n + i] = @intCast(rows);
    ints[3 * lanes_n + i] = @intCast(row0);
    for (0..rows) |r| ints[4 * lanes_n + row0 + r] = @intCast(i);
}

/// Bucket active lanes into 1 (single-stream) vs 16/32/64 (batched) so 1u skips empty CTAs without splitting 8u/16u slots.
pub fn bucketLanes(n: usize) u32 {
    return if (n <= 1) 1 else if (n <= 16) 16 else if (n <= 32) 32 else 64;
}

/// Whether a round's `n` rows take attn: 2 to 64 lanes of decode rows, text on contiguous caches, our glue.
pub fn useAttn(pass: anytype, n: usize) bool {
    if (comptime !@hasDecl(@TypeOf(pass.tri), "lanesGlue")) return false;
    if (pass.prompt_lanes) return false; // prompt rows take the lone pass's launches, a lane at a time
    const has_tp2 = if (comptime @hasField(@TypeOf(pass.m), "tp2")) pass.m.tp2 != null else false;
    const one_verify = @import("dflash.zig").overlapOptOn() and has_tp2 and pass.lanes.len == 1 and pass.lanes[0].keep != null;
    const min_lanes: usize = if (one_verify) 1 else 2;
    if (!attnLanesOn(attnLanesEnv(), pass.m.collective != null) or pass.lanes.len < min_lanes or pass.lanes.len > lanes_n or n > att_rows) return false;
    if (wt.index_heads != 4 or pass.tri.lanesGlue() == null) return false;
    for (pass.lanes) |l| {
        if (l.seq.media != null or l.seq.pg.pt != 0 or l.rows == 0 or l.rows > glue.ahead_rows) return false;
        if (l.seq.kc.len > wt.layers_n / 4 or l.seq.scores != pass.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return false;
    }
    return true;
}

/// Uploads the lane table attn reads: each attention layer's caches a lane, the lanes' positions and rows.
pub fn stageAttn(pass: anytype) !void {
    const tab = pass.s.hostLanes();
    @memset(tab, 0);
    const ints: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[state.lanes_ptrs..]));
    @memset(ints[4 * lanes_n ..][0..att_rows], -1);
    var row0: usize = 0;
    for (pass.lanes, 0..) |l, i| {
        for (0..l.seq.kc.len) |ai| putCaches(tab, ai, i, l.seq.kc[ai].ptr, l.seq.vc[ai].ptr, l.seq.ikc[ai].ptr, l.seq.pooled[ai].ptr);
        putLane(tab, i, row0, l.pos, l.rows);
        row0 += l.rows;
    }
    try pass.upload(pass.s.lanes_tab, tab);
}

/// The round's attention in one launch a kernel, the per-lane passes' programs over the round's rows; where our glue
pub fn attn(pass: anytype, lw: anytype, ai: usize, pa: u64, gated: u64, xs: u64) !bool {
    if (comptime !@hasDecl(@TypeOf(pass.tri), "lanesGlue")) return error.NativeGlueRequired;
    const s = pass.s;
    const g = pass.tri.lanesGlue() orelse return error.NativeGlueRequired;
    const n = pass.rows;
    const lp = s.lanes_tab + ai * lanes_n * 4 * 8;
    const li = s.lanes_tab + state.lanes_ptrs;
    var max_rows: usize = 0;
    var max_blocks: usize = 0;
    var chunks: usize = 0;
    var cap: usize = 0;
    for (pass.lanes) |l| {
        const ends = l.pos + l.rows;
        max_rows = @max(max_rows, l.rows);
        if (ends / wt.index_ratio > wt.index_top) max_blocks = @max(max_blocks, @min(state.scoreStride(l.seq.cap), cdiv(ends, wt.index_ratio)));
        chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), 512));
        cap = @max(cap, l.seq.cap);
    }
    // one stride for every lane's rows of the engine's block scores (reserved for the longest cache)
    const nb = state.scoreStride(cap);
    const scores = pass.lanes[0].seq.scores;
    const wg = @import("cuda_window_graph.zig");
    const flex = pass.lanes_gdn_staged and wg.sharedFlexOn();
    const launch_lanes: usize = if (flex) bucketLanes(pass.lanes.len) else pass.lanes.len;
    const launch_rows: usize = if (pass.lanes_gdn_staged) pass.lanes_gdn_row_cap else max_rows;
    const launch_chunks: usize = if (flex and pass.lanes.len > 1) wt.nch else @max(chunks, 1);
    const launch_blocks: usize = if (flex) wg.bucketScoreGrid(max_blocks, nb, cap) * 256 else max_blocks;
    try g.attnPrepLanes(pass.stream, pa, lp, li, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, s.q, s.iq, wt.eps, n, lw.heads);
    try g.qsaPoolLanes(pass.stream, lp, li, lw.ik_scale.ptr, s.inv, wt.eps, launch_lanes, launch_rows);
    if (launch_blocks > 0) try g.qsaScoresLanes(pass.stream, s.iq, lp, li, scores, nb, launch_lanes, launch_rows, launch_blocks);
    var a: cuda.Args = .{};
    inline for (.{ scores, li, s.qids, s.qnk, s.qspr, cint(nb), cint(wt.index_idw), cint(wt.index_top), cint(wt.index_ratio) }) |v| a.add(v);
    try cuda.launch.launch(pass.k.select_lanes, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 1024 } }, pass.stream, &a);
    if (pass.hooks.dfly2) |df2| {
        if (df2.graph_opt_in and df2.capture_lanes_fn != null) {
            try df2.onQsaLanesDev(pass.stream, ai, s.qids, s.qnk, s.qspr, li, n, lanes_n);
        } else {
            var lr_buf: [lanes_n]usize = undefined;
            var lp_buf: [lanes_n]usize = undefined;
            for (pass.lanes, 0..) |l, i| {
                lr_buf[i] = l.rows;
                lp_buf[i] = l.pos;
            }
            try df2.onQsaLanes(pass.stream, ai, s.qids, s.qnk, s.qspr, lr_buf[0..pass.lanes.len], lp_buf[0..pass.lanes.len]);
        }
    }
    try g.attnChunksLanes(pass.stream, s.q, lp, li, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, n, lw.heads, launch_chunks);
    if (pass.tri.mergeGateGlue() == null) {
        try g.attnMergeLanes(pass.stream, s.po, s.pm, s.pl, li, s.ao, s.qnk, s.qspr, n, lw.heads);
        return false;
    }
    try g.attnMergeGateLanes(pass.stream, s.po, s.pm, s.pl, li, s.ao, s.qnk, s.qspr, n, lw.heads, pa, gated, xs);
    return true;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

test "TF_FLASHNEXT_ATTN_LANES: unset on at one rank and off at two, 1 on at both, 0 off at both" {
    try std.testing.expect(attnLanesOn(null, false));
    try std.testing.expect(!attnLanesOn(null, true));
    try std.testing.expect(attnLanesOn(true, false) and attnLanesOn(true, true));
    try std.testing.expect(!attnLanesOn(false, false) and !attnLanesOn(false, true));
}

test "prompt lanes: a lane may pass the attention block; an empty lane, an overrun, a kept rollback or a wrong total is refused" {
    var hist: [2]i64 = .{ 0, 0 };
    const seq: state.SeqState = .{ .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = undefined, .history = &hist, .cap = 4096, .scores = 0 };
    var kept: Keep = undefined; // only its presence is read
    const ok = [_]Lane{ .{ .seq = seq, .pos = 0, .rows = 1000 }, .{ .seq = seq, .pos = 100, .rows = 300, .last = true } };
    try checkPromptLanes(&ok, 1300);
    try std.testing.expectError(error.UnexpectedTensor, checkPromptLanes(&ok, 1299)); // the rows do not add up
    try std.testing.expectError(error.UnexpectedTensor, checkPromptLanes(&ok, 0));
    try std.testing.expectError(error.UnexpectedTensor, checkPromptLanes(&.{.{ .seq = seq, .pos = 0, .rows = 0 }}, 0));
    try std.testing.expectError(error.UnexpectedTensor, checkPromptLanes(&.{.{ .seq = seq, .pos = 4000, .rows = 100 }}, 100)); // past its cache
    try std.testing.expectError(error.UnexpectedTensor, checkPromptLanes(&.{.{ .seq = seq, .pos = 0, .rows = 100, .keep = &kept }}, 100));
    // the same lane a decode round's check refuses: more rows than one attention block
    try std.testing.expectError(error.UnexpectedTensor, checkLanes(&ok, 1300));
    try std.testing.expectEqual(@as(usize, 1), slots(1));
    try std.testing.expectEqual(@as(usize, 1), slots(att_rows));
    try std.testing.expectEqual(@as(usize, 2), slots(att_rows + 1));
    try std.testing.expectEqual(@as(usize, 6), slots(1536));
}
