//! FlashNext lane lifecycle, prefill/verify/commit/draft routing, acceptance telemetry, and
//! opt-in aligned committed-prefix full target logit capture for DFly2-QSA.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const dfly2 = @import("dfly2_qsa.zig");
const cap = @import("dfly2_qsa_capture.zig");
const cfg_mod = @import("dfly2_qsa_config.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const be = lanes.backend;

pub const mode_tag_plain: u32 = 0;
pub const mode_tag_mtp: u32 = 1;
pub const mode_tag_dflash2: u32 = 2;
pub const mode_tag_dfly2_qsa: u32 = 3;

pub fn modeTag(self: anytype) u32 {
    if (comptime @hasField(@TypeOf(self.*), "dfly2")) {
        if (self.dfly2 != null) return mode_tag_dfly2_qsa;
    }
    if (comptime @hasField(@TypeOf(self.*), "dflash")) {
        if (self.dflash != null) return mode_tag_dflash2;
    }
    if (comptime @hasField(@TypeOf(self.*), "head")) {
        if (self.head != null) return mode_tag_mtp;
    }
    return mode_tag_plain;
}

/// Allocate per-stream zero-KV DFly2-QSA state (44.1 KiB device buffer: 1 hidden row + 5x2051 indices)
/// and always reset per-stream diagnostic counters cleanly on open/reuse.
pub fn openSlot(self: anytype, l: anytype) !void {
    l.dfly2_v_row0 = 0;
    l.dfly2_v_rows = 0;
    l.dfly2_v_cap = 0;
    l.dfly2_v_fed0 = 0;
    l.dfly2_last_clipped = false;
    l.dfly2_step_index = 0;
    l.dfly2_last_exported_fed = 0;
    if (l.draft == null) return;
    if (l.dfly2_slot == null) {
        l.dfly2_slot = try cap.Slot.init(self.engine.driver);
    } else {
        l.dfly2_slot.?.invalidate();
        l.dfly2_slot.?.stats = .{};
    }
}

/// Release per-stream zero-KV DFly2-QSA state and emit optional per-request telemetry when `TF_DFLY2_LOG=1`.
pub fn dropSlot(self: anytype, l: anytype) void {
    if (l.dfly2_slot) |*sl| {
        if (self.dfly2) |dr| {
            if (dr.log_enabled and sl.stats.rounds > 0) {
                std.log.info(
                    "dfly2-qsa close: weight_path={s} linear_code={s} gqa_kernel_path={s} rounds={d} proposed={d} accepted={d} clipped={d} tau={d:.3} S1={d:.3} S2={d:.3} S3={d:.3} S4={d:.3} S5={d:.3} S6={d:.3} S7={d:.3}",
                    .{
                        dr.weightPathName(),
                        dr.linearCodeName(),
                        dr.gqaKernelPath(),
                        sl.stats.rounds,
                        sl.stats.proposed,
                        sl.stats.accepted,
                        sl.stats.clipped_rounds,
                        sl.stats.tau(),
                        sl.stats.slotSurvival(0),
                        sl.stats.slotSurvival(1),
                        sl.stats.slotSurvival(2),
                        sl.stats.slotSurvival(3),
                        sl.stats.slotSurvival(4),
                        sl.stats.slotSurvival(5),
                        sl.stats.slotSurvival(6),
                    },
                );
            }
        }
        sl.deinit();
    }
    l.dfly2_slot = null;
    l.dfly2_v_row0 = 0;
    l.dfly2_v_rows = 0;
    l.dfly2_v_cap = 0;
    l.dfly2_v_fed0 = 0;
    l.dfly2_last_clipped = false;
    l.dfly2_step_index = 0;
    l.dfly2_last_exported_fed = 0;
}

/// Prefix-cache restore safety: invalidate cached anchor hidden/indices so the next 1-row target
/// pass populates exact committed state without changing prompt-cache snapshot layouts.
pub fn invalidateSlot(l: anytype) void {
    if (l.dfly2_slot) |*sl| sl.invalidate();
    l.dfly2_v_rows = 0;
    l.dfly2_v_cap = 0;
}

/// Prompt prefill chunk for DFly2-QSA: captures ONLY the final prompt row (`last == true`) directly
/// into `l.dfly2_slot` with strict `< ids.len` clamping; zero persistent drafter KV writes.
pub fn prefillChunk(
    self: anytype,
    l: anytype,
    d: *mtp.Draft,
    ids: []const u32,
    at: usize,
    stop: usize,
    marks: anytype,
) !void {
    const dr = self.dfly2.?;
    if (stop > d.cap or stop <= at) return error.PromptTooLong;
    if (l.seq.fed != at or d.drafted != 0) return error.PositionMismatch;
    d.media = if (l.seq.media) |*m| m.view() else null;
    const last = stop == ids.len;
    const hook: ?cap.CaptureHook = if (last) dr.captureHook(1, true) else null;
    try self.engine.forward(@TypeOf(self.tri()), self.tri(), &l.seq, ids[at..stop], .{
        .logits = if (last) .last else .none,
        .prompt = true,
        .marks = marks,
        .dfly2 = hook,
    });
    if (l.dfly2_slot) |*sl| {
        sl.recordHighIds(ids[at..stop], dr.screenRows(), dfly2.VOCAB);
    }
    if (last) {
        if (l.dfly2_slot) |*sl| {
            try dr.commitRow(self.stream, sl, 1, 0, ids.len);
        }
    }
}

/// Record where a stream's verify rows landed inside `dr.verify_topk` / `dr.verify_hidden`.
pub fn noteVerify(self: anytype, s: *lanes.Stream, row0: usize, rows: usize, row_cap: usize, fed0: usize) !void {
    if (comptime !@hasField(@TypeOf(self.*), "dfly2")) return;
    if (self.dfly2 == null) return;
    const l = try self.lane(s);
    l.dfly2_v_row0 = row0;
    l.dfly2_v_rows = rows;
    l.dfly2_v_cap = row_cap;
    l.dfly2_v_fed0 = fed0;
}

/// Optional parity tap: dump committed rows' full BF16 target logits (exact 248,320 vocab) when
/// `TF_DFLY2_COMMITTED_LOGITS_PATH` is set. Zero cost when unset.
pub fn exportFirstCommittedLogits(self: anytype, s: *lanes.Stream, l: anytype, position: u64, token_id: u32) !void {
    const path = cfg_mod.committedLogitsPath() orelse return;
    const io = self.io orelse return;
    const mtag = modeTag(self);
    if (l.dfly2_step_index == 0) {
        try cap.appendStreamBinding(self.gpa, io, path, s.id, mtag);
    }
    const raw = std.mem.sliceAsBytes(l.seq.logits)[0 .. prompt.vocabulary * 2];
    try cap.appendCommittedLogits(io, path, cap.streamIdHash(s.id), l.dfly2_step_index, position, position, token_id, mtag, false, raw);
    l.dfly2_step_index += 1;
    if (mtag == mode_tag_dflash2) l.dfly2_last_exported_fed = @intCast(position);
}

/// Optional parity tap for verified speculative windows in committed path order before rollback/draft.
/// Guarded by `l.dfly2_last_exported_fed` so calling from both `draft` and `keepFn` never double-writes.
pub fn exportVerifyCommittedLogits(
    self: anytype,
    s: *lanes.Stream,
    l: anytype,
    d: *const mtp.Draft,
    kept_rows: []const u32,
    follow: []const u32,
) !void {
    const path = cfg_mod.committedLogitsPath() orelse return;
    const io = self.io orelse return;
    try cap.validateCommittedPath(kept_rows, d.rows, follow.len);
    const end_fed = d.fed0 + kept_rows.len;
    if (end_fed <= l.dfly2_last_exported_fed) return;
    const mtag = modeTag(self);
    if (l.dfly2_step_index == 0) {
        try cap.appendStreamBinding(self.gpa, io, path, s.id, mtag);
    }
    const buf = try self.gpa.alloc(u8, prompt.vocabulary * 2);
    defer self.gpa.free(buf);
    try self.stream.synchronize();
    const base_pos: u64 = @intCast(d.fed0 + 1);
    const sid = cap.streamIdHash(s.id);
    for (kept_rows, 0..) |row, r| {
        const pos = base_pos + r;
        if (pos <= l.dfly2_last_exported_fed) continue;
        const row_ptr = d.scores() + @as(u64, row) * prompt.vocabulary * 2;
        try cuda.memory.download(self.engine.driver, row_ptr, buf);
        const tok = follow[row];
        try cap.appendCommittedLogits(io, path, sid, l.dfly2_step_index, pos, pos, tok, mtag, false, buf);
        l.dfly2_step_index += 1;
    }
    l.dfly2_last_exported_fed = end_fed;
}

/// Solo (`c = 1`) and batched (`c > 1`) DFly2-QSA drafting:
/// 1. Roll back target KV/DeltaNet to exact committed prefix (`kept` rows).
/// 2. Optionally dump committed-prefix full target logits (`TF_DFLY2_COMMITTED_LOGITS_PATH`).
/// 3. Commit surviving `source_row = row0 + kept - 1` into each stream's zero-KV `Slot` (clamped `< fed`).
/// 4. Record per-stream & global acceptance telemetry (`tau`, `S_1..S_7`, clip counts).
/// 5. Run DFly2-QSA B8 in chunks of up to `dr.max_bs` (`16`) streams and fill `l.chain`.
pub fn draft(self: anytype, requests: []const be.DraftRequest) !void {
    if (requests.len == 0) return;
    const dr = self.dfly2.?;
    defer lanes_draft.depthLog(self, requests);
    const rule = lanes_draft.rule(self, requests.len);

    // Stage active valid requests in batches of at most `dfly2.MAX_BS` (16).
    const LanePtr = @typeInfo(@TypeOf(self.lanes.getPtr(requests[0].stream))).optional.child;
    var active_reqs: [dfly2.MAX_BS]dfly2.DraftReq = undefined;
    var active_lanes: [dfly2.MAX_BS]LanePtr = undefined;
    var active_streams: [dfly2.MAX_BS]*lanes.Stream = undefined;
    var active_n: usize = 0;

    // Batch all DeltaNet rollbacks in one staged/graphed pass via `rollbackMany` (eliminates serial per-lane launches at c>1).
    {
        var rb_seqs: [64]*prompt.Seq = undefined;
        var rb_ds: [64]*mtp.Draft = undefined;
        var rb_keeps: [64]usize = undefined;
        var rb_n: usize = 0;
        for (requests) |r| {
            if (r.lanes != null) return error.DFly2QSATreesUnsupported;
            const l = try self.lane(r.stream);
            const d = if (l.draft) |*x| x else return error.NoDraftHead;
            if (r.rows) |path| {
                if (path.len == 0 or r.follow.len < path.len) return error.PositionMismatch;
                for (path, 0..) |row, i| if (row != i) return error.DFly2QSATreesUnsupported;
                try exportVerifyCommittedLogits(self, r.stream, l, d, path, r.follow);
                if (rb_n == rb_seqs.len) {
                    try self.ops().rollbackMany(rb_seqs[0..rb_n], rb_ds[0..rb_n], rb_keeps[0..rb_n]);
                    rb_n = 0;
                }
                rb_seqs[rb_n] = &l.seq;
                rb_ds[rb_n] = d;
                rb_keeps[rb_n] = path.len;
                rb_n += 1;
            } else if (d.open) {
                if (rb_n == rb_seqs.len) {
                    try self.ops().rollbackMany(rb_seqs[0..rb_n], rb_ds[0..rb_n], rb_keeps[0..rb_n]);
                    rb_n = 0;
                }
                rb_seqs[rb_n] = &l.seq;
                rb_ds[rb_n] = d;
                rb_keeps[rb_n] = d.rows;
                rb_n += 1;
            }
        }
        if (rb_n > 0) {
            if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
                if (self.stage_prof) |sp| sp.setCurrentStreams(&.{requests[0].stream});
            }
            defer if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
                if (self.stage_prof) |sp| sp.clearCurrentStreams();
            };
            try self.ops().rollbackMany(rb_seqs[0..rb_n], rb_ds[0..rb_n], rb_keeps[0..rb_n]);
        }
    }

    // Batch commit of surviving verify rows (single pinned H2D + single GPU launch for B>1).
    var commit_jobs: [64]dfly2.CommitJob = undefined;
    var commit_n: usize = 0;
    const prof_inactive = if (comptime @hasField(@TypeOf(self.*), "stage_prof")) self.stage_prof == null else true;
    const use_batch_commit = requests.len > 1 and prof_inactive;

    for (requests) |r| {
        const l = try self.lane(r.stream);
        var anchor: u32 = undefined;

        if (r.rows) |path| {
            anchor = r.follow[path.len - 1];

            // Record realized acceptance telemetry for the round that just verified.
            if (l.dfly2_slot) |*sl| {
                sl.recordHighIds(r.follow[0..path.len], dr.screenRows(), dfly2.VOCAB);
                const proposed_k = l.chain.n;
                if (cap.recordVerifiedRound(&sl.stats, &dr.stats, proposed_k, path.len - 1, l.dfly2_last_clipped)) |round_idx| {
                    sl.observeTau(proposed_k, path.len);
                    if (dr.accept_log_path) |apath| {
                        var sp_f32: [dfly2.NUM_PROPOSALS]f32 = @splat(1.0);
                        const np = @min(proposed_k, dfly2.NUM_PROPOSALS);
                        for (0..np) |pi| sp_f32[pi] = @floatCast(l.chain.probs[pi]);
                        try cap.appendAcceptRound(
                            dr.io,
                            apath,
                            r.stream.id,
                            "DFly2-QSA",
                            round_idx,
                            proposed_k,
                            path.len,
                            sp_f32[0..np],
                            l.dfly2_last_clipped,
                            false,
                        );
                    }
                }
                // Commit surviving `source_row = v_row0 + path.len - 1` clamped strictly `< l.seq.fed`.
                if (l.dfly2_v_rows >= path.len and l.dfly2_v_cap > 0) {
                    const src_row = l.dfly2_v_row0 + path.len - 1;
                    if (use_batch_commit) {
                        if (l.seq.fed == 0 or src_row >= l.dfly2_v_cap) return error.DFly2QSACaptureOverflow;
                        if (commit_n == commit_jobs.len) {
                            try dr.commitRowsBatch(self.stream, commit_jobs[0..commit_n]);
                            commit_n = 0;
                        }
                        commit_jobs[commit_n] = .{
                            .slot_hidden = sl.hiddenPtr(),
                            .slot_indices = sl.indicesPtr(),
                            .slot_counts = sl.countsPtr(),
                            .verify_row_cap = @intCast(l.dfly2_v_cap),
                            .source_row = @intCast(src_row),
                            .committed_len = @intCast(l.seq.fed),
                        };
                        commit_n += 1;
                        sl.source_pos = l.seq.fed - 1;
                        sl.valid = true;
                    } else {
                        var qspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
                        if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
                            if (self.stage_prof) |sp| qspan_opt = sp.beginGpu(.qsa_prep, self.stream, .main);
                        }
                        try dr.commitRow(self.stream, sl, l.dfly2_v_cap, src_row, l.seq.fed);
                        if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
                            if (self.stage_prof) |sp| {
                                if (qspan_opt) |*qspan| sp.endGpu(qspan, &.{r.stream});
                            }
                        }
                    }
                } else {
                    sl.invalidate();
                }
            }
            l.dfly2_v_rows = 0;
        } else {
            anchor = self.value(r.first orelse return error.NoFirstToken);
        }

        const fed = l.seq.fed;
        if (r.position != fed + 1) return error.PositionMismatch;

        l.chain.n = 0;
        l.chain.is_tree = false;
        l.suffix_n = 0;
        l.suffix_q = 0.0;
        l.dfly2_last_clipped = false;

        // If slot was invalidated (e.g. prefix-cache restore before first target decode pass), emit 0 drafts
        // so the next 1-row target verify pass cleanly populates `prev_hidden` and `qsa_indices`.
        const sl = if (l.dfly2_slot) |*x| x else continue;
        if (!sl.valid) continue;
        sl.recordHighIds(&.{anchor}, dr.screenRows(), dfly2.VOCAB);

        const room = l.seq.cap -| (fed + 1);
        const max_k = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rule.greedy)), @min(room, dfly2.NUM_PROPOSALS));
        if (max_k == 0) continue;

        active_reqs[active_n] = .{
            .seq = &l.seq,
            .slot = sl,
            .anchor = anchor,
            .anchor_pos = fed,
            .max_k = max_k,
        };
        active_lanes[active_n] = l;
        active_streams[active_n] = r.stream;
        active_n += 1;

        if (active_n == dfly2.MAX_BS) {
            if (commit_n > 0) {
                try dr.commitRowsBatch(self.stream, commit_jobs[0..commit_n]);
                commit_n = 0;
            }
            try flushDraftBatch(self, dr, active_reqs[0..active_n], active_lanes[0..active_n], active_streams[0..active_n]);
            active_n = 0;
        }
    }

    if (commit_n > 0) {
        try dr.commitRowsBatch(self.stream, commit_jobs[0..commit_n]);
        commit_n = 0;
    }
    if (active_n > 0) {
        try flushDraftBatch(self, dr, active_reqs[0..active_n], active_lanes[0..active_n], active_streams[0..active_n]);
    }
}

fn flushDraftBatch(
    self: anytype,
    dr: *dfly2.Drafter,
    reqs: []const dfly2.DraftReq,
    lanes_out: anytype,
    streams_out: []const *lanes.Stream,
) !void {
    if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
        if (self.stage_prof) |sp| sp.setCurrentStreams(streams_out);
    }
    defer if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
        if (self.stage_prof) |sp| sp.clearCurrentStreams();
    };
    var results: [dfly2.MAX_BS]dfly2.DraftResult = undefined;
    try dr.draftBatch(@TypeOf(self.tri()), self.engine, self.tri(), reqs, results[0..reqs.len]);
    for (lanes_out, results[0..reqs.len]) |l, res| {
        for (0..res.count) |i| {
            l.chain.tokens[i] = res.tokens[i];
            l.chain.probs[i] = @floatCast(res.probs[i]);
        }
        l.chain.n = res.count;
        l.chain.is_tree = false;
        l.dfly2_last_clipped = res.clipped;
    }
    if (comptime @hasField(@TypeOf(self.*), "stage_prof")) {
        if (self.stage_prof) |sp| sp.touchWindowEnd(streams_out);
    }
}
