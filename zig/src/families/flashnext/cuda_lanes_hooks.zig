//! Flash-Next CUDA lane backend verify, keep, draft, tree, probability and release hooks.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const lanes_dflash = @import("cuda_lanes_dflash.zig");
const lanes_dfly2 = @import("cuda_lanes_dfly2.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const draws = @import("cuda_lanes_draws.zig");
const fast = @import("cuda_window_fast.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const pipe_time = @import("cuda_fitq_pipe.zig");
const round_streams: usize = 64;

pub fn Hooks(comptime Tri: type, comptime Cuda: type, comptime dropLane: anytype) type {
    return struct {
        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }
        pub fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const self = of(ptr);
            if (self.dflash) |dr| dr.beginRound();
            const use_stack = @import("dflash.zig").overlapOptOn() and windows.len <= round_streams;
            var seqs_s: [round_streams]*prompt.Seq = undefined;
            var ids_s: [round_streams]u32 = undefined;
            var at_window_s: [round_streams]usize = undefined;
            var row_ids_s: [round_streams][mtp.wide_rows]u32 = undefined;
            var drafted_s: [round_streams]usize = undefined;
            const seqs = if (use_stack) seqs_s[0..windows.len] else try self.gpa.alloc(*prompt.Seq, windows.len);
            defer if (!use_stack) self.gpa.free(seqs);
            const ids = if (use_stack) ids_s[0..windows.len] else try self.gpa.alloc(u32, windows.len);
            defer if (!use_stack) self.gpa.free(ids);
            const at_window = if (use_stack) at_window_s[0..windows.len] else try self.gpa.alloc(usize, windows.len);
            defer if (!use_stack) self.gpa.free(at_window);
            const row_ids = if (use_stack) row_ids_s[0..windows.len] else try self.gpa.alloc([mtp.wide_rows]u32, windows.len);
            defer if (!use_stack) self.gpa.free(row_ids);
            const drafted = if (use_stack) drafted_s[0..windows.len] else try self.gpa.alloc(usize, windows.len);
            defer if (!use_stack) self.gpa.free(drafted);
            var plain: usize = 0;
            var held: usize = 0;
            var held_rows: usize = 0;
            // Fast plain-mode bypass for DFlash2: when all windows are 1-row, plain threshold holds,
            // skip_ingest is on, TP=1, and no draft window is open, run the CUDA-graphed engine.round()
            // path directly (zero tap writes, zero rollback snapshots, zero drafter ingest).
            var fast_plain_df2 = false;
            if (self.dflash) |dr| {
                if (self.ranks == null and dr.skip_ingest and windows.len > 0) {
                    var all_one_closed = true;
                    var pos_sum: u64 = 0;
                    for (windows) |w| {
                        const l = try self.lane(w.stream);
                        if (w.rows() != 1 or w.held != 0 or w.parents != null) {
                            all_one_closed = false;
                            break;
                        }
                        if (l.draft) |d| {
                            if (d.open) {
                                all_one_closed = false;
                                break;
                            }
                        }
                        pos_sum += w.positions[0];
                    }
                    if (all_one_closed and (dr.plain.holds(windows.len, pos_sum) or dr.last_skip_plain)) {
                        fast_plain_df2 = true;
                    }
                }
            }
            for (windows, out, 0..) |w, *o, wi| {
                if (w.held != 0) return error.HeldDraftsNotBuilt;
                const l = try self.lane(w.stream);
                const rows = w.rows();
                if (l.draft != null and !fast_plain_df2) {
                    if (rows > @max(mtp.window(), mtp.lone_rows)) return error.WindowTooWide;
                    if (w.parents) |parents| {
                        if (self.dfly2 != null) return error.DFly2QSATreesUnsupported;
                        const tree_mod = @import("cuda_tree.zig");
                        if (self.ranks != null or rows > tree_mod.max_rows or parents.len != rows or w.masks.len != 0 or mtp.isSampled(w.stream.sampling)) return error.TreesNotBuilt;
                        var depths_buf: [tree_mod.max_rows]u32 = undefined;
                        for (parents, 0..) |p, r| {
                            if (r == 0) {
                                if (p != -1) return error.TreesNotBuilt;
                                depths_buf[0] = 0;
                            } else {
                                if (p < 0 or p >= @as(i32, @intCast(r))) return error.TreesNotBuilt;
                                depths_buf[r] = depths_buf[@intCast(p)] + 1;
                            }
                            if (w.positions[r] != l.seq.fed + 1 + depths_buf[r]) return error.PositionMismatch;
                        }
                    } else {
                        for (w.positions, 0..) |p, r| if (p != l.seq.fed + 1 + r) return error.PositionMismatch;
                    }
                    row_ids[wi][0] = w.pending;
                    @memcpy(row_ids[wi][1..rows], w.tokens);
                    drafted[held] = wi;
                    held += 1;
                    held_rows += rows;
                } else {
                    if (w.parents != null) return error.HeldDraftsNotBuilt;
                    if (rows != 1) return error.CannotRewind;
                    if (w.positions[0] != l.seq.fed + 1) return error.PositionMismatch;
                    if (l.draft) |*d| {
                        // Keep Draft metadata coherent for idempotent keepFn/rollback(keep=1) -> settle() no-op.
                        d.fed0 = l.seq.fed;
                        d.rows = 1;
                        d.open = false;
                    }
                    seqs[plain] = &l.seq;
                    ids[plain] = w.pending;
                    at_window[plain] = wi;
                    plain += 1;
                }
                if (w.tokens.len > 0) @memcpy(o.drafts[0..w.tokens.len], w.tokens);
            }
            const env_rows = try @import("sys").environment.read(usize, "TF_FLASHNEXT_WINDOW_ROWS", mtp.round_rows);
            const cap = @min(@min(env_rows, mtp.round_rows), self.engine.chunk);
            const verify_t0 = if (self.dflash != null and held > 0) pipe_time.nowNs() else 0;
            try @import("cuda_lanes_verify.zig").windows(self, windows, out, drafted[0..held], row_ids, cap);
            if (self.dflash) |dr| {
                if (held > 0) {
                    dr.last_verify_ms = @as(f64, @floatFromInt(pipe_time.nowNs() -| verify_t0)) / 1_000_000.0;
                    dr.last_verify_streams = held;
                    dr.last_verify_rows = held_rows;
                    dr.last_verify_round = dr.rounds;
                    dr.last_verify_had_plain_only = plain > 0;
                } else {
                    dr.last_verify_ms = 0.0;
                    dr.last_verify_streams = 0;
                    dr.last_verify_rows = 0;
                }
            }
            // a greedy row's id from the card (cuda_round_argmax.zig): only a row whose draw reads its logits downloads
            const use_plain_stack = use_stack and plain <= round_streams;
            var picks_s: [round_streams]u32 = undefined;
            var need_s: [round_streams]bool = undefined;
            var picked_s: [round_streams]?u32 = undefined;
            const picks = if (use_plain_stack) picks_s[0..plain] else try self.gpa.alloc(u32, plain);
            defer if (!use_plain_stack) self.gpa.free(picks);
            const need = if (use_plain_stack) need_s[0..plain] else try self.gpa.alloc(bool, plain);
            defer if (!use_plain_stack) self.gpa.free(need);
            const picked = if (use_plain_stack) picked_s[0..plain] else try self.gpa.alloc(?u32, plain);
            defer if (!use_plain_stack) self.gpa.free(picked);
            const dump_logits = @import("dfly2_qsa_config.zig").committedLogitsPath() != null;
            for (need, at_window[0..plain]) |*x, wi| x.* = dump_logits or !draws.greedy(windows[wi].stream.sampling, windows[wi].masks);
            @memset(picked, null);
            var at: usize = 0;
            while (at < plain) : (at += round_streams) {
                const n = @min(round_streams, plain - at);
                var plain_ss: [round_streams]*lanes.Stream = undefined;
                var vspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
                if (self.stage_prof) |sp| {
                    for (at_window[at..][0..n], 0..) |wi, i| {
                        plain_ss[i] = windows[wi].stream;
                        sp.beginVerifyWindow(windows[wi].stream, 1, n, n);
                    }
                    sp.setCurrentStreams(plain_ss[0..n]);
                    vspan_opt = sp.beginGpu(.verify, self.stream, .main);
                }
                defer if (self.stage_prof) |sp| sp.clearCurrentStreams();
                // two cards: the leader's round frame carries whether the split head picks the ids (Session.round)
                const got = if (self.ranks) |r|
                    try r.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr, picks[at..][0..n], need[at..][0..n], .{})
                else
                    try self.engine.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr, picks[at..][0..n], need[at..][0..n], false);
                if (self.stage_prof) |sp| {
                    if (vspan_opt) |*vspan| sp.endGpu(vspan, plain_ss[0..n]);
                    sp.noteVerifyExec(plain_ss[0..n], self.engine.last_verify_exec, false);
                }
                if (got) for (picked[at..][0..n], picks[at..][0..n]) |*x, id| {
                    x.* = id;
                };
            }
            if (self.stage_prof) |sp| {
                if (plain > 0) {
                    const draw_t0 = pipe_time.nowNs();
                    try draws.plain(self.gpa, seqs[0..plain], windows, at_window[0..plain], picked, out);
                    const draw_dt = pipe_time.nowNs() -| draw_t0;
                    var all_plain_ss: [round_streams]*lanes.Stream = undefined;
                    var pat: usize = 0;
                    while (pat < plain) : (pat += round_streams) {
                        const pn = @min(round_streams, plain - pat);
                        for (at_window[pat..][0..pn], 0..) |wi, i| all_plain_ss[i] = windows[wi].stream;
                        sp.recordHostOnly(.verify_draws, all_plain_ss[0..pn], draw_dt, false);
                    }
                } else {
                    try draws.plain(self.gpa, seqs[0..plain], windows, at_window[0..plain], picked, out);
                }
            } else {
                try draws.plain(self.gpa, seqs[0..plain], windows, at_window[0..plain], picked, out);
            }
            if (dump_logits) {
                for (at_window[0..plain]) |wi| {
                    const w = windows[wi];
                    const l = try self.lane(w.stream);
                    try lanes_dfly2.exportFirstCommittedLogits(self, w.stream, l, w.positions[0], out[wi].sampled[0]);
                }
            }
        }

        /// Each window keeps its first rows (a chain's prefix): the DeltaNet states replayed over them alone.
        pub fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const self = of(ptr);
            if (self.stage_prof) |sp| {
                for (windows) |w| sp.noteKeepCalled(w.stream);
            }
            if (self.ranks) |r| if (fast.on()) {
                // --tp 2, TF_FLASHNEXT_WINDOW_FAST: the windows' keeps in one command
                var qs: [round_streams]*prompt.Seq = undefined;
                var ds: [round_streams]*mtp.Draft = undefined;
                var cs: [round_streams]usize = undefined;
                var n: usize = 0;
                for (windows, paths) |w, path| {
                    if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                    for (path, 0..) |row, i| if (row != i) return error.CannotRewind;
                    const l = try self.lane(w.stream);
                    if (l.draft) |*d| {
                        if (n == round_streams) {
                            try r.keepMany(Tri, self.tri(), qs[0..n], ds[0..n], cs[0..n]);
                            n = 0;
                        }
                        qs[n] = &l.seq;
                        ds[n] = d;
                        cs[n] = path.len;
                        n += 1;
                    } else if (path.len != w.rows()) return error.CannotRewind;
                }
                if (n > 0) try r.keepMany(Tri, self.tri(), qs[0..n], ds[0..n], cs[0..n]);
                return;
            };
            const any_tree = for (windows) |w| {
                if (w.parents != null) break true;
            } else false;
            if (!any_tree and windows.len > 1 and windows.len <= round_streams) {
                var qs: [round_streams]*prompt.Seq = undefined;
                var ds: [round_streams]*mtp.Draft = undefined;
                var cs: [round_streams]usize = undefined;
                var n: usize = 0;
                for (windows, paths) |w, path| {
                    if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                    for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                    const l = try self.lane(w.stream);
                    if (l.draft) |*d| {
                        try lanes_dfly2.exportVerifyCommittedLogits(self, w.stream, l, d, path, l.dfly2_last_sampled[0..w.rows()]);
                        qs[n] = &l.seq;
                        ds[n] = d;
                        cs[n] = path.len;
                        n += 1;
                    } else if (path.len != w.rows()) return error.CannotRewind;
                }
                if (n > 0) {
                    var keep_ss: [round_streams]*lanes.Stream = undefined;
                    var kn: usize = 0;
                    if (self.stage_prof) |sp| {
                        for (windows) |w| {
                            const l = self.lanes.getPtr(w.stream) orelse continue;
                            if (l.draft != null and kn < round_streams) {
                                keep_ss[kn] = w.stream;
                                kn += 1;
                            }
                        }
                        sp.setCurrentStreams(keep_ss[0..kn]);
                    }
                    defer if (self.stage_prof) |sp| sp.clearCurrentStreams();
                    try self.ops().rollbackMany(qs[0..n], ds[0..n], cs[0..n]);
                }
                return;
            }
            for (windows, paths) |w, path| {
                if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                const l = try self.lane(w.stream);
                // A one-row plain bypass already exported this position and
                // has no open draft. Do not read or settle a stale window.
                if (self.dflash != null and windows.len == 1 and w.rows() == 1 and
                    l.dfly2_step_index > 0 and l.dfly2_last_exported_fed == w.positions[0]) continue;
                if (l.draft) |*d| {
                    try lanes_dfly2.exportVerifyCommittedLogits(self, w.stream, l, d, path, l.dfly2_last_sampled[0..w.rows()]);
                    if (self.stage_prof) |sp| sp.setCurrentStreams(&.{w.stream});
                    defer if (self.stage_prof) |sp| sp.clearCurrentStreams();
                    if (w.parents != null or d.tree_open) {
                        try self.ops().keepTree(&l.seq, d, path);
                    } else {
                        for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                        try self.ops().rollback(&l.seq, d, path.len);
                    }
                } else {
                    for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                    if (path.len != w.rows()) return error.CannotRewind;
                }
            }
        }

        /// The head absorbs the kept rows and chains the next window's drafts (Python decode.draft).
        pub fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            const self = of(ptr);
            if (self.head == null) return error.NoDraftHead;
            if (self.dfly2 != null) return lanes_dfly2.draft(self, requests);
            if (self.dflash != null) return lanes_dflash.draft(self, requests);
            defer lanes_draft.depthLog(self, requests);
            const rule = lanes_draft.rule(self, requests.len);
            // a shared round's chains: their heads in one pass a step (the drafts each would get alone)
            var batched: [mtp_ops.max_lanes]bool = @splat(false);
            if (lanes_draft.batchHeads() and requests.len > 1 and requests.len <= mtp_ops.max_lanes) try lanes_draft.batched(self, requests, &batched);
            for (requests, 0..) |r, ri| {
                if (ri < batched.len and batched[ri]) continue;
                if (r.lanes != null) return error.TreesNotBuilt;
                const l = try self.lane(r.stream);
                const d = if (l.draft) |*x| x else return error.NoDraftHead;
                // the window's kept rows: rollback is idempotent, so a later keep finds it done
                if (r.rows) |path| try self.ops().rollback(&l.seq, d, path.len) else {
                    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
                }
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                // the window's rows past the cache's room cannot run: fewer drafts there
                const count = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rule.greedy)), l.seq.cap - l.seq.fed - 1);
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                    try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                } else {
                    const first = self.value(r.first orelse return error.NoFirstToken);
                    try self.ops().draft(d, &.{first}, d.prompt_last, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                }
            }
        }

        /// The held chain or tree as host tokens (and parents for trees): the round loop verifies them.
        pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null) return null;
            if (l.suffix_n > 0) return .{ .count = @intCast(l.suffix_n), .tokens = try gpa.dupe(u32, l.suffix_tokens[0..l.suffix_n]) };
            const tokens = try gpa.dupe(u32, l.chain.slice());
            errdefer gpa.free(tokens);
            const parents = if (l.chain.is_tree and l.chain.n > 0) try gpa.dupe(i32, l.chain.parents[0..l.chain.n]) else null;
            return .{ .count = @intCast(l.chain.n), .tokens = tokens, .parents = parents };
        }

        /// Each held draft's chance under the head/drafter (windows.nodeChances): joint path probability.
        pub fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null) return false;
            if (l.suffix_n > 0) {
                if (out.len > l.suffix_n) return false;
                var chance: f64 = 1;
                for (out) |*o| {
                    chance *= l.suffix_q;
                    o.* = chance;
                }
                return true;
            }
            if (out.len > l.chain.n) return false;
            if (l.chain.is_tree) {
                @memcpy(out, l.chain.joint_probs[0..out.len]);
                return true;
            }
            var chance: f64 = 1;
            for (out, l.chain.probs[0..out.len]) |*o, p| {
                chance *= p;
                o.* = chance;
            }
            return true;
        }

        pub fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self = of(ptr);
            // a finished reply's state to the cache first, the lane still standing (the cache copies it by stream)
            if (self.lanes.getPtr(s)) |l| @import("cuda_lanes_end.zig").offer(self, s, l);
            if (self.lanes.fetchRemove(s)) |kv| {
                var l = kv.value;
                if (self.reply_copy) {
                    // its reply end's copy runs on: the lane is parked (nothing freed or drained), so the reply
                    self.reply_copy = false;
                    self.settleParked();
                    self.parked = l;
                    return;
                }
                // its rounds drain first, or the process ends: a failed wait never frees what the GPU may still use
                @import("qwen_vision").completion.drain(self.engine.driver, self.stream);
                dropLane(self, &l);
            }
        }
    };
}
