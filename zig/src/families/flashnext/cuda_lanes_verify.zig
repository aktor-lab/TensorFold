//! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const draws = @import("cuda_lanes_draws.zig");
const lanes_dfly2 = @import("cuda_lanes_dfly2.zig");
const be = lanes.backend;
const fast = @import("cuda_window_fast.zig");
const pipe_time = @import("cuda_fitq_pipe.zig");

/// Windows a shared pass takes at most (a round's streams).
const round_streams = 64;

fn canPick(self: anytype) bool {
    if (comptime !@hasField(@TypeOf(self.*), "engine")) return false;
    return self.ranks != null and self.engine.canVerifyPick();
}

fn canTopk(self: anytype) bool {
    if (comptime !@hasField(@TypeOf(self.*), "engine")) return false;
    return self.ranks != null and self.engine.canVerifyTopk();
}

/// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.wide_rows]u32, cap: usize) !void {
    const dfly2_cap: usize = if (comptime @hasField(@TypeOf(self.*), "dfly2"))
        (if (self.dfly2) |dr| @min(cap, dr.verify_cap) else cap)
    else
        cap;
    var seqs: [round_streams]*prompt.Seq = undefined;
    var ds: [round_streams]*mtp.Draft = undefined;
    var idss: [round_streams][]const u32 = undefined;
    var picks_buf: [mtp.round_rows]u32 = undefined;
    var at: usize = 0;
    while (at < drafted.len) {
        var n: usize = 0;
        var rows: usize = 0;
        while (at + n < drafted.len and n < round_streams) : (n += 1) {
            const w = wins[drafted[at + n]];
            if (n > 0 and (rows + w.rows() > dfly2_cap or w.rows() > mtp.window() or wins[drafted[at]].rows() > mtp.window() or w.parents != null or wins[drafted[at]].parents != null)) break;
            const l = try self.lane(w.stream);
            seqs[n] = &l.seq;
            ds[n] = &l.draft.?;
            idss[n] = row_ids[drafted[at + n]][0..w.rows()];
            rows += w.rows();
        }
        var picked = canPick(self) and rows <= picks_buf.len;
        if (picked) {
            for (drafted[at..][0..n]) |wi| {
                if (!draws.greedy(wins[wi].stream.sampling, wins[wi].masks)) {
                    picked = false;
                    break;
                }
            }
        }
        var topk_k: u16 = 0;
        if (!picked and canTopk(self) and rows <= mtp.round_rows and (n == 1 or cap > 1)) {
            const tp2 = @import("cuda_tp2.zig");
            var max_k: usize = 0;
            var ok = true;
            for (drafted[at..][0..n]) |wi| {
                if (wins[wi].masks.len != 0) {
                    ok = false;
                    break;
                }
                if (draws.greedy(wins[wi].stream.sampling, wins[wi].masks)) continue;
                const sm = wins[wi].stream.sampling orelse {
                    ok = false;
                    break;
                };
                if (sm.temperature <= 0 or sm.top_k == 0 or sm.top_k > tp2.topk_max) {
                    ok = false;
                    break;
                }
                max_k = @max(max_k, sm.top_k);
            }
            if (ok and max_k > 0) topk_k = @intCast(max_k);
        }
        const one_staged = n == 1 and cap > 1 and self.ranks != null and (picked or topk_k > 0) and @import("dflash.zig").overlapOptOn();
        const has_prof = comptime @hasField(@TypeOf(self.*), "stage_prof");
        var prof_ss: [round_streams]*lanes.Stream = undefined;
        var vspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
        if (has_prof) {
            if (self.stage_prof) |sp| {
                for (drafted[at..][0..n], 0..) |wi, i| {
                    prof_ss[i] = wins[wi].stream;
                    sp.beginVerifyWindow(wins[wi].stream, wins[wi].rows(), n, rows);
                }
                sp.setCurrentStreams(prof_ss[0..n]);
                vspan_opt = sp.beginGpu(.verify, self.stream, .main);
            }
        }
        defer if (has_prof) {
            if (self.stage_prof) |sp| sp.clearCurrentStreams();
        };
        if ((n == 1 and !one_staged) or cap <= 1) {
            // TF_FLASHNEXT_GRAPH_TAIL: draws' own condition for its row best, known before the pass
            for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").bestFirst(wins[wi].stream.sampling, wins[wi].masks);
            var row0: usize = 0;
            for (seqs[0..n], ds[0..n], idss[0..n], drafted[at..][0..n]) |q, d, ids, wi| {
                const fed = q.fed;
                if (comptime @hasField(@TypeOf(self.*), "engine")) {
                    if (wins[wi].parents) |parents| {
                        try self.ops().verifyTree(q, d, ids, parents);
                    } else if (picked or topk_k > 0) {
                        if (self.ranks) |r| {
                            var tap_row: [1]u32 = undefined;
                            var extra = rankExtra(self, &.{ids}, &tap_row);
                            if (picked) extra.picks = picks_buf[row0..][0..ids.len];
                            extra.topk = topk_k;
                            try r.verify(@TypeOf(self.tri()), self.tri(), q, d, ids, extra);
                        } else unreachable;
                    } else {
                        var o = self.ops();
                        if (comptime @hasField(@TypeOf(self.*), "dfly2")) {
                            if (self.dfly2) |dr| o.dfly2 = dr.captureHook(ids.len, false);
                        }
                        try o.verify(q, d, ids);
                    }
                } else try self.ops().verify(q, d, ids);
                try noteTaps(self, wins[wi].stream, ids.len, fed);
                try lanes_dfly2.noteVerify(self, wins[wi].stream, 0, ids.len, ids.len, fed);
                row0 += ids.len;
            }
        } else if (self.ranks) |r| {
            // with DFlash2 the windows' taps from the drafter's cursor on, each lane's row named for rank 1
            var feds: [round_streams]usize = undefined;
            for (seqs[0..n], 0..) |q, i| feds[i] = q.fed;
            var taps_rows: [round_streams]u32 = undefined;
            var extra = rankExtra(self, idss[0..n], &taps_rows);
            if (picked) extra.picks = picks_buf[0..rows];
            extra.topk = topk_k;
            try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, extra);
            for (drafted[at..][0..n], idss[0..n], feds[0..n]) |wi, ids, fed| try noteTaps(self, wins[wi].stream, ids.len, fed);
        } else {
            var feds: [round_streams]usize = undefined;
            for (seqs[0..n], 0..) |q, i| feds[i] = q.fed;
            var o = self.ops();
            const dfly2_vcap: usize = if (comptime @hasField(@TypeOf(self.*), "dfly2"))
                (if (self.dfly2) |dr| dr.verify_cap else rows)
            else
                rows;
            if (comptime @hasField(@TypeOf(self.*), "dfly2")) {
                if (self.dfly2) |dr| o.dfly2 = dr.captureHook(dfly2_vcap, false);
            }
            try o.verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
            var row0: usize = 0;
            for (drafted[at..][0..n], idss[0..n], feds[0..n]) |wi, ids, fed| {
                try noteTaps(self, wins[wi].stream, ids.len, fed);
                try lanes_dfly2.noteVerify(self, wins[wi].stream, row0, ids.len, dfly2_vcap, fed);
                row0 += ids.len;
            }
        }
        if (has_prof) {
            if (self.stage_prof) |sp| {
                if (vspan_opt) |*vspan| sp.endGpu(vspan, prof_ss[0..n]);
                var any_best_queued = false;
                for (ds[0..n]) |d| {
                    if (d.best_queued) any_best_queued = true;
                }
                if (comptime @hasField(@TypeOf(self.*), "engine")) {
                    sp.noteVerifyExec(prof_ss[0..n], self.engine.last_verify_exec, any_best_queued);
                }
            }
        }
        passLog(n, rows);
        const draws_t0: u64 = if (has_prof and self.stage_prof != null) pipe_time.nowNs() else 0;
        if (picked) {
            var row0: usize = 0;
            for (drafted[at..][0..n]) |wi| {
                const nr = wins[wi].rows();
                @memcpy(out[wi].sampled[0..nr], picks_buf[row0..][0..nr]);
                row0 += nr;
            }
        } else if (topk_k > 0) {
            if (comptime @hasField(@TypeOf(self.*), "engine")) {
                const tp2 = @import("cuda_tp2.zig");
                const draw = @import("cuda_mtp_draw.zig");
                const raw = self.engine.gotTopk(rows, topk_k);
                var row0: usize = 0;
                for (drafted[at..][0..n], ds[0..n]) |wi, d| {
                    const nr = wins[wi].rows();
                    var pending: [mtp.max_rows]u32 = undefined;
                    for (0..nr) |r| {
                        pending[r] = tp2.drawMergedRow(self.engine.gpa, raw, rows, row0 + r, topk_k, @import("cuda_prompt_wt.zig").vocab / 2, d.fed0 + 1 + r, wins[wi].stream.sampling) catch |err| {
                            if (err == error.ProposalNonfinite) draw.badVerify(d, r, null, false, false);
                            return err;
                        };
                    }
                    @memcpy(out[wi].sampled[0..nr], pending[0..nr]);
                    row0 += nr;
                }
            } else unreachable;
        } else if (n > 1 and cap > 1 and (self.ranks == null or fast.on())) {
            var sms: [round_streams]?mtp.Sampling = undefined;
            var masks: [round_streams][]const u32 = undefined;
            var outputs: [round_streams][]u32 = undefined;
            for (drafted[at..][0..n], 0..) |wi, i| {
                sms[i] = wins[wi].stream.sampling;
                masks[i] = wins[wi].masks;
                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
            }
            try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
        if (has_prof) {
            if (self.stage_prof) |sp| {
                const draws_dt = pipe_time.nowNs() -| draws_t0;
                sp.recordHostOnly(.verify_draws, prof_ss[0..n], draws_dt, false);
            }
        }
        if (@import("dfly2_qsa_config.zig").committedLogitsPath() != null) {
            if (comptime @hasField(@TypeOf(self.*), "dfly2")) {
                for (drafted[at..][0..n]) |wi| {
                    const l = try self.lane(wins[wi].stream);
                    const nr = wins[wi].rows();
                    @memcpy(l.dfly2_last_sampled[0..nr], out[wi].sampled[0..nr]);
                }
            }
        }
        at += n;
    }
}

/// With DFlash2: the verify just run wrote this window's taps at the drafter's cursor, for positions fed...
fn noteTaps(self: anytype, s: *lanes.Stream, rows: usize, fed: usize) !void {
    if (comptime !@hasField(@TypeOf(self.*), "dflash")) return;
    const dr = self.dflash orelse return;
    try dr.noteVerify(&(try self.lane(s)).slot.?, rows, fed);
}

/// --tp 2 with DFlash2: a shared pass's taps from the drafter's cursor, `rows` each lane's first taps row for rank 1's
fn rankExtra(self: anytype, idss: []const []const u32, rows: []u32) @import("cuda_rank_engine.zig").Session.Extra {
    if (comptime !@hasField(@TypeOf(self.*), "dflash")) return .{};
    const dr = self.dflash orelse return .{};
    var at = dr.cursor;
    for (idss, rows[0..idss.len]) |ids, *r| {
        r.* = @intCast(at);
        at += ids.len;
    }
    return .{ .rows = rows[0..idss.len], .taps = dr.stepTaps() };
}

/// TF_FLASHNEXT_DEPTH_LOG=2: one line a verify pass, its wall time (ms since the epoch), windows and rows, for the
fn passLog(windows_n: usize, rows: usize) void {
    const v = std.c.getenv("TF_FLASHNEXT_DEPTH_LOG") orelse return;
    if (!std.mem.eql(u8, std.mem.span(v), "2")) return;
    const ms = pipe_time.wallMs();
    std.log.info("verify pass: t {d} windows {d} rows {d}", .{ ms, windows_n, rows });
}

test {
    _ = @import("cuda_lanes_verify_test.zig");
}
