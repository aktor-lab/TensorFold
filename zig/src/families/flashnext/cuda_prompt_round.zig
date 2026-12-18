//! Flash-Next Engine batched decode round execution and device argmax / top-k helpers.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const round_graph = @import("cuda_round_graph.zig");
const round_argmax = @import("cuda_round_argmax.zig");
const lockstep = @import("cuda_lockstep.zig");
const Seq = @import("cuda_prompt_seq.zig").Seq;
const vocab = wt.vocab;
const pocket = @import("cuda_pocket.zig");
const window_graph = @import("cuda_window_graph.zig");

pub fn round(e: anytype, comptime Tri: type, tri: Tri, seqs: []const *Seq, ids: []const u32, out: u64, picks: ?[]u32, need: []const bool, pick: bool) !bool {
    if (seqs.len == 0 or seqs.len != ids.len) return error.UnexpectedTensor;
    try e.joinRollback();
    if (picks) |pk| if (pk.len != seqs.len or need.len != seqs.len) return error.UnexpectedTensor;
    if (pick) {
        if (e.tp2 == null) return error.UnexpectedTensor;
        for (need) |x| if (x) return error.UnexpectedTensor;
    }
    var cap: usize = 0;
    for (seqs) |q| {
        if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
        cap = @max(cap, q.cap);
    }
    const rows = try e.gpa.alloc(batch.Lane, seqs.len);
    defer e.gpa.free(rows);
    const s = try e.reserve(seqs.len);
    // each row's attention runs on the block scores (one-launch lanes write all seqs.len rows)
    const scores = try e.reserveScores(cap, seqs.len);
    for (rows, seqs) |*l, q| l.* = .{ .seq = q.view(scores), .pos = q.fed };
    // an untaught stream's row reads no pocket: a round of them alone leaves it out, a mixed one scales it by 0
    const untaught = try e.gpa.alloc(bool, seqs.len);
    defer e.gpa.free(untaught);
    const scales = try e.gpa.alloc(f32, seqs.len);
    defer e.gpa.free(scales);
    for (untaught, seqs) |*u, q| u.* = q.untaught;
    const reads = pocket.reads(untaught, scales);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = rows[0].seq,
        .lanes = rows,
        .hooks = .{ .logits = .all, .logits_out = out, .head_pick = if (pick) try e.pickPairs(seqs.len) else 0 },
    };
    const has_media = for (seqs) |q| {
        if (q.media != null) break true;
    } else false;
    // the round as a step graph (TF_FLASHNEXT_DECODE_GRAPH), keyed by each lane's caches and, without graph reuse,
    const named = for (seqs) |q| {
        if (q.gen == 0) break false;
    } else true;
    var graphed = false;
    if (named and !has_media and e.roundGraphs() and e.offloadCanGraph(seqs.len)) {
        const g = &e.round_graph;
        try g.begin(e.gpa, .round);
        try e.keyPass(s, scores, out);
        try g.word(@intFromBool(p.attnLanes(ids.len)));
        try g.word(@intFromBool(@import("cuda_batch_gdn_lanes.zig").canStageWide(rows, s, p.m, false)));
        try g.word(p.hooks.head_pick);
        const reuse = window_graph.reuseSetting();
        for (seqs, rows) |q, l| try round_graph.lane(g, if (reuse) 1 else q.gen, l);
        const chunk = round_graph.Chunk(batch.Pass(Tri)){ .p = &p, .ids = ids, .pos0 = 0 };
        const a = try lockstep.pick(e.lockstep, .round, g, .{});
        try e.lockGo();
        graphed = try g.apply(a, e.stream.*, chunk);
        if (comptime @hasField(std.meta.Child(@TypeOf(e)), "last_verify_exec")) {
            if (graphed) {
                e.last_verify_exec = switch (a.op) {
                    .replay => .{ .mode = .graph_replay, .reason = "round_graph_cache_hit_replay" },
                    .capture => .{ .mode = .graph_capture, .reason = "round_graph_captured_and_launched" },
                    .update => .{ .mode = .graph_update, .reason = "round_graph_updated_and_launched" },
                    .eager => .{ .mode = .graph_replay, .reason = "round_graph_applied" },
                };
            } else {
                e.last_verify_exec = if (a.op == .eager)
                    .{ .mode = .eager, .reason = "round_graph_warmup_eager" }
                else
                    .{ .mode = .fallback, .reason = "round_graph_capture_failed_fallback_eager" };
            }
        }
    } else if (comptime @hasField(std.meta.Child(@TypeOf(e)), "last_verify_exec")) {
        const reason: []const u8 = if (!named)
            "seq_gen_zero_ungraphable"
        else if (has_media)
            "media_present"
        else if (!e.roundGraphs())
            "round_graph_disabled_or_uncapturable"
        else
            "offload_disables_round_graph";
        e.last_verify_exec = .{ .mode = .eager, .reason = reason };
    }
    try e.lockGo();
    if (!graphed) try p.chunk(ids, 0, null);
    if (pick) return roundPicked(e, picks, seqs);
    // after the pass or its graph, outside it: the step keys stay as they were
    const device = picks != null and e.device_argmax and e.collective == null;
    const row_bytes = vocab * 2;
    // the rows a draw still reads: two or more come in one copy of the span from the first to the last of them
    var first: usize = 0;
    var last: usize = 0;
    var needed: usize = 0;
    if (device) {
        for (need, 0..) |x, r| if (x) {
            if (needed == 0) first = r;
            last = r;
            needed += 1;
        };
        if (e.round_ids == null) e.round_ids = try round_argmax.Ids.load(e.driver);
        try e.round_ids.?.queue(e.stream.*, out, vocab, vocab, seqs.len);
        if (needed >= 2) try e.round_ids.?.queueSpan(e.stream.*, out + first * row_bytes, (last + 1 - first) * row_bytes);
    }
    try e.complete();
    const d = e.stream.d;
    if (device) @memcpy(picks.?, e.round_ids.?.got(seqs.len));
    const span: []const u8 = if (needed >= 2) e.round_ids.?.spanned((last + 1 - first) * row_bytes) else &.{};
    // switched off (or no picks): every row its own synchronous copy, as before; one readback site (cuda_readback_sites
    for (seqs, 0..) |q, r| {
        const want = !device or need[r];
        if (want and span.len > 0) @memcpy(std.mem.sliceAsBytes(q.logits)[0..row_bytes], span[(r - first) * row_bytes ..][0..row_bytes]);
        if (want and span.len == 0) try cuda.memory.download(d, out + r * vocab * 2, std.mem.sliceAsBytes(q.logits)[0 .. vocab * 2]);
        q.fed += 1;
    }
    return device;
}

/// Whether a two-card leader's round takes the split head's cross-card pick: greedy ids asked for every row
pub fn picksOnly(e: anytype, picks: ?[]u32, need: []const bool) bool {
    if (e.tp2 == null or picks == null or !e.device_argmax) return false;
    for (need) |x| if (x) return false;
    return true;
}

/// Whether two-card greedy verify windows can take the split head's cross-card pick instead of gathering full logits.
pub fn canVerifyPick(e: anytype) bool {
    return e.tp2 != null and e.head_q.fitq != null and e.head_q.n != vocab and e.device_argmax and !@import("cuda_batch_state.zig").verifyHostLogits();
}

/// Whether two-card sampled verify windows (`1 <= top_k <= 256`, unmasked) can exchange local top-k instead of full log
pub fn canVerifyTopk(e: anytype) bool {
    return e.tp2 != null and e.head_q.fitq != null and e.head_q.n != vocab and !@import("cuda_batch_state.zig").verifyHostLogits() and @import("cuda_mtp_draw.zig").on();
}

/// The round ids' device pairs (cuda_round_argmax.Ids, loaded on first use) for `n` rows.
pub fn pickPairs(e: anytype, n: usize) !u64 {
    if (e.round_ids == null) e.round_ids = try round_argmax.Ids.load(e.driver);
    return e.round_ids.?.pairsAt(e.driver, n);
}

/// Device `[2][slab]` top-k staging buffer for `n` rows × `k` candidates (DF-1b).
pub fn topkBuf(e: anytype, n: usize, k: usize) !u64 {
    if (e.round_ids == null) e.round_ids = try round_argmax.Ids.load(e.driver);
    const lay = @import("cuda_tp2.zig").topkLayout(n, k);
    return e.round_ids.?.topkAt(e.driver, 2 * lay.slab);
}

/// Host `[2][slab]` top-k bytes downloaded on the leader after a DF-1b verify pass.
pub fn gotTopk(e: anytype, n: usize, k: usize) []const u8 {
    const lay = @import("cuda_tp2.zig").topkLayout(n, k);
    return e.round_ids.?.gotTopk(2 * lay.slab);
}

/// After a picking round's pass: the pairs' ids into picks (the leader's), every stream one token on; true.
fn roundPicked(e: anytype, picks: ?[]u32, seqs: []const *Seq) !bool {
    const ri = &e.round_ids.?;
    if (picks != null) try ri.queuePairs(e.stream.*, seqs.len);
    try e.complete();
    if (picks) |pk| for (pk, ri.gotPairs(seqs.len)) |*id, pair| {
        id.* = pair.id;
    };
    for (seqs) |q| q.fed += 1;
    return true;
}
