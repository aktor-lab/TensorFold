//! Several streams' drafted windows in one batched pass (Engine.windows), each row's bits its lone pass's.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const vocab = @import("cuda_prompt_wt.zig").vocab;
const window_graph = @import("cuda_window_graph.zig");
const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
const lockstep = @import("cuda_lockstep.zig");
const Engine = prompt.Engine;
const Seq = prompt.Seq;

/// Re-export DFly2-QSA window graph eligibility check from `cuda_window_graph.zig`.
pub const dfly2WindowGraphBlockReason = window_graph.dfly2WindowGraphBlockReason;

/// A drafted window as a graph (one chunk, scores left on the device, no media or adds); true once run. At two ranks
pub fn forwardGraph(e: *Engine, comptime Tri: type, p: *batch.Pass(Tri), seq: *Seq, ids: []const u32, hooks: batch.Hooks) !bool {
    const is_dfly2 = hooks.dfly2 != null;
    if (!window_graph.enabled()) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "window_graph_env_disabled" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (hooks.logits != .all) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "logits_not_all" };
        if (is_dfly2 and !hooks.prompt) e.verify_proof.observe(e.last_verify_exec, true, false);
        return false;
    }
    if (hooks.host_logits) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "host_logits_requested" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (hooks.moe_add != null) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "moe_add_present" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (dfly2WindowGraphBlockReason(hooks, ids.len, @import("cuda_batch_state.zig").att_rows)) |reason| {
        e.last_verify_exec = .{ .mode = .eager, .reason = reason };
        e.verify_proof.observe(e.last_verify_exec, true, false);
        return false;
    }
    if (ids.len > @import("cuda_mtp.zig").wide_rows or ids.len > p.s.cap) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "rows_exceed_window_graph_cap" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (!e.graphable()) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "engine_not_graphable" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (!e.offloadCanGraph(ids.len)) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "offload_disables_window_graph" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (seq.media != null) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "media_present" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (p.m.pocket != null) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "pocket_present" };
        e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
        return false;
    }
    if (is_dfly2 and p.s.pos == 0) {
        e.last_verify_exec = .{ .mode = .eager, .reason = "dfly2_graph_blocked_null_pos_dev" };
        e.verify_proof.observe(e.last_verify_exec, true, false);
        return false;
    }
    const key = window_graph.Key.init(seq, seq.fed, ids.len, p.s, p.seq.scores, @intFromPtr(p.m.layers.ptr), hooks);
    const a = try lockstep.pick(e.lockstep, .window, &e.graphs.window, .{ e.gpa, key });
    try e.lockGo();
    try window_graph.stageWindow(p, ids, seq.fed);
    try e.graphs.window.apply(e.gpa, e.stream.*, a, key, window_graph.Chunk(batch.Pass(Tri)){ .p = p, .ids = ids, .pos0 = seq.fed });
    e.last_verify_exec = e.graphs.window.last_exec;
    e.verify_proof.observe(e.last_verify_exec, is_dfly2, false);
    seq.fed += ids.len;
    return true;
}

/// A stream's window in a shared pass: its rows, and where its rollback rows, hidden rows and scores go (0: none).
pub const Window = struct { seq: *Seq, ids: []const u32, keep: ?*const batch.Keep = null, streams: u64 = 0, logits: u64 = 0 };

/// Several streams' windows in one batched pass, each row's bits its lone pass's; `out` holds every row's scores, `taps
pub fn windows(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: ?@import("dflash_taps.zig").Taps) !void {
    return windowsPick(e, Tri, tri, wins, out, taps, null, false);
}

/// `windows` with optional two-card cross-card greedy head pick (`pick`).
pub fn windowsPick(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: ?@import("dflash_taps.zig").Taps, picks: ?[]u32, pick: bool) !void {
    return windowsHead(e, Tri, tri, wins, out, taps, picks, pick, 0, false);
}

/// Bucket verify row counts: exact 1..8 (zero dummy work on 1u), step-2 (9..12), 16, step-4 (17..64), step-8 (65..128).
pub fn bucketVerifyRows(total: usize, limit: usize) usize {
    const b: usize = if (total <= 8) total else if (total <= 12) std.mem.alignForward(usize, total, 2) else if (total <= 16) 16 else if (total <= 64) std.mem.alignForward(usize, total, 4) else std.mem.alignForward(usize, total, 8);
    return @min(b, limit);
}

/// `windows` with optional two-card head reduction: greedy cross-card `pick` (8 B/row) or sampled cross-card top-`k`
pub fn windowsHead(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: ?@import("dflash_taps.zig").Taps, picks: ?[]u32, pick: bool, topk_k: u16, download_topk: bool) !void {
    return windowsHeadBounded(e, Tri, tri, wins, out, taps, picks, pick, topk_k, download_topk, 0);
}

/// `shared_rows` is the writable row count common to the logits and DFlash2 tap slabs at their current offsets.
pub fn windowsHeadBounded(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: ?@import("dflash_taps.zig").Taps, picks: ?[]u32, pick: bool, topk_k: u16, download_topk: bool, shared_rows: usize) !void {
    return windowsHeadBoundedDfly2(e, Tri, tri, wins, out, taps, null, picks, pick, topk_k, download_topk, shared_rows);
}

/// `windowsHeadBounded` with optional read-only DFly2-QSA upper-five QSA index + final hidden capture hook.
pub fn windowsHeadBoundedDfly2(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: ?@import("dflash_taps.zig").Taps, dfly2: ?@import("dfly2_qsa_capture.zig").CaptureHook, picks: ?[]u32, pick: bool, topk_k: u16, download_topk: bool, shared_rows: usize) !void {
    if (wins.len == 0) return error.UnexpectedTensor;
    try e.joinRollback();
    const tp2 = @import("cuda_tp2.zig");
    var total: usize = 0;
    var cap: usize = 0;
    for (wins) |w| {
        if (w.ids.len == 0 or w.seq.fed + w.ids.len > w.seq.cap) return error.UnexpectedTensor;
        total += w.ids.len;
        cap = @max(cap, w.seq.cap);
    }
    if (total > e.chunk) return error.UnexpectedTensor;
    if (pick) {
        if (e.tp2 == null or topk_k != 0) return error.UnexpectedTensor;
        if (picks) |pk| if (pk.len != total) return error.UnexpectedTensor;
    }
    if (topk_k != 0) {
        if (e.tp2 == null or topk_k > tp2.topk_max) return error.UnexpectedTensor;
    }
    const mtp_rows = @import("cuda_mtp.zig").round_rows;
    const overlap = @import("dflash.zig").overlapOptOn();
    const use_stack = overlap and wins.len <= 32 and total <= mtp_rows;
    const graph = overlap and window_graph.enabled() and e.graphable() and e.ngram_dev != null;
    const tp2_pad = graph and e.tp2 != null and pick and topk_k == 0 and total <= mtp_rows and wins.len <= gdn_lanes.gdn_lanes_max;
    const att_cap = @import("cuda_batch_state.zig").att_rows;
    const dfly2_lanes_graph_ok = dfly2 != null and window_graph.dfly2SharedGraphBlockReason(dfly2, total, att_cap) == null;
    const tp1_limit = @min(shared_rows, e.chunk, if (dfly2 != null) @import("dfly2_qsa.zig").VERIFY_CAP else @import("cuda_mtp.zig").base_rows);
    const tp1_pad = graph and !e.graphs.shared.off and !e.ranked() and e.heads.eql(.qwen4_moe) and (taps != null or dfly2_lanes_graph_ok) and
        wins.len >= 2 and wins.len <= gdn_lanes.gdn_lanes_max and total <= tp1_limit;
    const padded_cap = if (tp1_pad)
        bucketVerifyRows(total, tp1_limit)
    else if (tp2_pad)
        bucketVerifyRows(total, @min(e.chunk, mtp_rows))
    else
        total;
    var lanes_s: [32]batch.Lane = undefined;
    var ids_s: [mtp_rows]u32 = undefined;
    var untaught_s: [mtp_rows]bool = undefined;
    var scales_s: [mtp_rows]f32 = undefined;
    const lanes = if (use_stack) lanes_s[0..wins.len] else try e.gpa.alloc(batch.Lane, wins.len);
    defer if (!use_stack) e.gpa.free(lanes);
    const ids = if (use_stack) ids_s[0..total] else try e.gpa.alloc(u32, total);
    defer if (!use_stack) e.gpa.free(ids);
    // an untaught stream's rows read no pocket, as in a round
    const untaught = if (use_stack) untaught_s[0..total] else try e.gpa.alloc(bool, total);
    defer if (!use_stack) e.gpa.free(untaught);
    const scales = if (use_stack) scales_s[0..total] else try e.gpa.alloc(f32, total);
    defer if (!use_stack) e.gpa.free(scales);
    const s = try e.reserve(padded_cap);
    const scores = try e.reserveScores(cap, s.cap);
    var at: usize = 0;
    for (wins, lanes) |w, *l| {
        l.* = .{ .seq = w.seq.view(scores), .pos = w.seq.fed, .rows = w.ids.len, .keep = w.keep, .streams = w.streams, .logits = w.logits };
        @memcpy(ids[at..][0..w.ids.len], w.ids);
        @memset(untaught[at..][0..w.ids.len], w.seq.untaught);
        at += w.ids.len;
    }
    const reads = pocket.reads(untaught, scales);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
    const head_pick: u64 = if (pick) try e.pickPairs(padded_cap) else 0;
    const head_topk_buf: u64 = if (topk_k != 0) try e.topkBuf(total, topk_k) else 0;
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lanes[0].seq,
        .lanes = lanes,
        .hooks = .{ .logits = .all, .logits_out = out, .taps = taps, .dfly2 = dfly2, .head_pick = head_pick, .head_topk_buf = head_topk_buf, .head_topk_k = topk_k },
    };
    const media = for (wins) |w| {
        if (w.seq.media != null) break true;
    } else false;
    const dfly2_block = window_graph.dfly2SharedGraphBlockReason(dfly2, padded_cap, att_cap);
    const attn = @import("cuda_batch_lanes.zig").useAttn(&p, padded_cap);
    const dfly2_shared_ok = dfly2 == null or (dfly2_block == null and attn);
    if (dfly2_shared_ok and window_graph.enabled() and p.m.pocket == null and e.graphable() and e.offloadCanGraph(padded_cap) and !media) {
        // staged, then the pass as a graph (at two ranks: rank 0's action; device-staged tables enable high replay)
        const staged = attn and (tp1_pad or head_pick != 0 or topk_k != 0) and
            gdn_lanes.canStage(lanes, s, p.m, false, tp1_pad) and
            for (lanes) |l| {
                if (l.streams != 0) break false;
            } else true;
        p.stage_tp1_verify = tp1_pad and staged;
        if (p.stage_tp1_verify) {
            // The graph writes the shared logits slab. The lane destinations and lengths vary across replays.
            for (lanes) |*l| l.logits = 0;
        }
        const run_ids: []const u32 = if (staged and padded_cap > total) blk: {
            @memset(ids_s[total..padded_cap], 0);
            break :blk ids_s[0..padded_cap];
        } else ids;
        var key = window_graph.SharedKey.initDfly2(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, if (taps) |t| t.out else 0, dfly2, head_pick, head_topk_buf, topk_k, attn, staged);
        if (staged) key.rows = @intCast(run_ids.len);
        const a = try lockstep.pick(e.lockstep, .shared, &e.graphs.shared, .{ e.gpa, key });
        try e.lockGo();
        try window_graph.stageWindow(&p, run_ids, 0);
        try e.graphs.shared.apply(e.gpa, e.stream.*, a, key, window_graph.Chunk(batch.Pass(Tri)){ .p = &p, .ids = run_ids, .pos0 = 0 });
        e.last_verify_exec = e.graphs.shared.last_exec;
        e.verify_proof.observe(e.last_verify_exec, dfly2 != null, true);
        if (p.stage_tp1_verify) {
            at = 0;
            for (wins) |w| {
                try p.copy(w.logits, out + at * vocab * 2, w.ids.len * vocab * 2);
                at += w.ids.len;
            }
        }
    } else {
        const reason: []const u8 = if (dfly2_block) |blk_r|
            blk_r
        else if (dfly2 != null and !attn)
            "dfly2_shared_graph_blocked_no_attn_lanes"
        else if (!window_graph.enabled())
            "window_graph_env_disabled"
        else if (p.m.pocket != null)
            "pocket_present"
        else if (!e.graphable())
            "engine_not_graphable"
        else if (!e.offloadCanGraph(padded_cap))
            "offload_disables_shared_graph"
        else if (media)
            "media_present"
        else
            "shared_graph_ineligible";
        e.last_verify_exec = .{ .mode = .eager, .reason = reason };
        e.verify_proof.observe(e.last_verify_exec, dfly2 != null, true);
        try e.lockGo();
        try p.chunk(ids, 0, null);
    }
    if (pick and picks != null) try e.round_ids.?.queuePairs(e.stream.*, total);
    if (topk_k != 0 and download_topk) try e.round_ids.?.queueTopk(e.stream.*, 2 * tp2.topkLayout(total, topk_k).slab);
    try e.complete();
    if (pick) if (picks) |pk| for (pk, e.round_ids.?.gotPairs(total)) |*id, pair| {
        id.* = pair.id;
    };
    // each stream's last row in its host scores only when asked: the drafted windows' draws read `out`
    const d = e.stream.d;
    const host = !pick and topk_k == 0 and @import("cuda_batch_state.zig").verifyHostLogits();
    at = 0;
    for (wins) |w| {
        at += w.ids.len;
        if (host) try cuda.memory.download(d, out + (at - 1) * vocab * 2, std.mem.sliceAsBytes(w.seq.logits)[0 .. vocab * 2]);
        w.seq.fed += w.ids.len;
    }
}

test "bucketVerifyRows buckets 1..64 tightly without crossing step boundaries" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), bucketVerifyRows(1, 64));
    try t.expectEqual(@as(usize, 3), bucketVerifyRows(3, 64));
    try t.expectEqual(@as(usize, 5), bucketVerifyRows(5, 64));
    try t.expectEqual(@as(usize, 8), bucketVerifyRows(8, 64));
    try t.expectEqual(@as(usize, 10), bucketVerifyRows(9, 64));
    try t.expectEqual(@as(usize, 12), bucketVerifyRows(11, 64));
    try t.expectEqual(@as(usize, 16), bucketVerifyRows(13, 64));
    try t.expectEqual(@as(usize, 20), bucketVerifyRows(17, 64));
    try t.expectEqual(@as(usize, 28), bucketVerifyRows(25, 64));
    try t.expectEqual(@as(usize, 56), bucketVerifyRows(53, 64));
    try t.expectEqual(@as(usize, 60), bucketVerifyRows(58, 64));
    try t.expectEqual(@as(usize, 64), bucketVerifyRows(61, 64));
    try t.expectEqual(@as(usize, 72), bucketVerifyRows(65, 128));
    try t.expectEqual(@as(usize, 112), bucketVerifyRows(112, 128));
    try t.expectEqual(@as(usize, 120), bucketVerifyRows(113, 128));
    try t.expectEqual(@as(usize, 128), bucketVerifyRows(121, 128));
    try t.expectEqual(@as(usize, 28), bucketVerifyRows(28, 30));
    try t.expectEqual(@as(usize, 30), bucketVerifyRows(29, 30));
}
