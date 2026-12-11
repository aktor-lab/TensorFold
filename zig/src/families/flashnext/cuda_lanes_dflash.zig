//! --drafter on Flash Next's lanes: prompt chunks tap the target for DFlash2's contexts, and a round's streams draft
const std = @import("std");
const lanes = @import("lanes");
const mtp = @import("cuda_mtp.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const df = @import("dflash.zig");
const df_frame = @import("dflash_frame.zig");
const drafts = @import("drafts.zig");
const tree_mod = @import("cuda_tree.zig");
const be = lanes.backend;
const fast = @import("cuda_window_fast.zig");
const pipe_time = @import("cuda_fitq_pipe.zig");

/// Serving-only opt-in for per-request in-RAM hybrid suffix-draft fallback (strictly OFF by default).
pub fn suffixEnabled() bool {
    const raw = std.c.getenv("TF_DFLASH2_SUFFIX") orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1");
}

/// TF_DFLASH2_SUFFIX_ROWS: a lone stream's widest copy window where the card takes wide ones (32: the shipped one).
pub fn suffixRows() usize {
    const raw = std.c.getenv("TF_DFLASH2_SUFFIX_ROWS") orelse return mtp.wide_rows;
    const v = std.fmt.parseInt(usize, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), 10) catch return mtp.wide_rows;
    return std.math.clamp(v, mtp.base_rows, mtp.wide_rows);
}

/// A lone card's measured copy verify past 32 rows: a row's cost over a one-row window's (GB10: 32 rows in 43.5 ms, 128 in 77.8).
pub fn wideRowCost(sm_minor: u32) f64 {
    return if (sm_minor == 1) 0.011 else 0.024;
}

/// The rows a lone stream's copy may fill now on a shared-wide load (GB10), once its wide buffers stand and no other stream holds them.
fn loneRows(self: anytype, l: anytype) usize {
    if (mtp.lone_rows <= mtp.base_rows or self.wide_refused) return mtp.base_rows;
    const d = if (l.draft) |*x| x else return mtp.base_rows;
    if (self.wide) |w| return if (w.lent and d.own == null) mtp.base_rows else mtp.lone_rows;
    self.wide = mtp.Wide.init(self.engine.driver, d.layout.heads, mtp.lone_rows) catch {
        self.wide_refused = true; // no room on the card: copies stay at the shipped window
        return mtp.base_rows;
    };
    return mtp.lone_rows;
}

/// Optional per-request suffix telemetry logging on lane close (strictly OFF by default).
pub fn suffixLogEnabled() bool {
    const raw = std.c.getenv("TF_DFLASH2_SUFFIX_LOG") orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1");
}

/// A drafting lane's context ring, its sequence starting at position 0 (a lane without drafts takes none).
pub fn openSlot(self: anytype, l: anytype) !void {
    if (l.draft == null) return;
    if (l.slot == null) {
        if (self.parts.on) {
            const ring = try self.parts.takeRing(self.engine.driver, df.ring_bytes);
            l.slot = df.Slot.initIn(ring);
        } else {
            l.slot = try df.Slot.init(self.engine.driver);
        }
    }
    self.dflash.?.restart(&l.slot.?, 0);
    if (l.suffix) |*sx| sx.reset();
    l.suffix_policy = .{};
    l.suffix_n = 0;
    l.suffix_q = 0.0;
    l.suffix_last_match = 0;
    l.suffix_last_proposed = 0;
    l.df_proposed_ema = 5.0;
    l.suffix_req_rounds = 0;
    l.suffix_req_hits = 0;
    l.suffix_req_proposed = 0;
    l.suffix_req_accepted = 0;
}

pub fn dropSlot(self: anytype, l: anytype) void {
    if (l.suffix) |*sx| {
        if (suffixLogEnabled()) {
            const total_hits: u64 = if (self.dflash) |dr| dr.suffix_hits else 0;
            const lost: u64 = if (self.dflash) |dr| dr.lost else 0;
            std.log.info(
                "dflash2 suffix close: req_rounds={d} req_hits={d} req_proposed={d} req_accepted={d} total_hits={d} lost={d}",
                .{ l.suffix_req_rounds, l.suffix_req_hits, l.suffix_req_proposed, l.suffix_req_accepted, total_hits, lost },
            );
        }
        sx.deinit(self.gpa);
        l.suffix = null;
    } else if (suffixLogEnabled() and self.dflash != null and l.slot != null) {
        const dr = self.dflash.?;
        std.log.info(
            "dflash2 suffix close: req_rounds={d} req_hits={d} req_proposed={d} req_accepted={d} total_hits={d} lost={d}",
            .{ l.suffix_req_rounds, l.suffix_req_hits, l.suffix_req_proposed, l.suffix_req_accepted, dr.suffix_hits, dr.lost },
        );
    }
    l.suffix_policy = .{};
    l.suffix_n = 0;
    l.suffix_q = 0.0;
    l.suffix_last_match = 0;
    l.suffix_last_proposed = 0;
    l.suffix_req_rounds = 0;
    l.suffix_req_hits = 0;
    l.suffix_req_proposed = 0;
    l.suffix_req_accepted = 0;
    if (l.slot) |*sl| {
        if (self.parts.on) self.parts.giveRing(self.gpa, sl.takeRing()) else sl.deinit();
    }
    l.slot = null;
}

/// The rows a drafting lane's window buffers hold streams for: a prompt chunk's for the MTP head, a window's with DFlas
pub fn draftRows(self: anytype) usize {
    return if (self.dflash != null) mtp.bufferRows() else self.engine.chunk;
}

/// Prompt rows [at, stop): with DFlash2 the pass taps its rows into the drafter's context (no head pass), else the
pub fn prefillChunk(self: anytype, l: anytype, d: *mtp.Draft, ids: []const u32, at: usize, stop: usize, marks: anytype) !void {
    const dr = self.dflash orelse return self.ops().prefillChunk(&l.seq, d, ids, at, stop, marks);
    if (stop > d.cap or stop <= at or stop - at > dr.tap_rows) return error.PromptTooLong;
    if (l.seq.fed != at or d.drafted != 0) return error.PositionMismatch;
    d.media = if (l.seq.media) |*m| m.view() else null;
    const last = stop == ids.len;
    const hooks: @import("cuda_prompt.zig").batch.Hooks = .{ .logits = if (last) .last else .none, .prompt = true, .taps = dr.promptTaps() };
    // --tp 2: rank 1 runs the chunk with the same taps and takes its rows into the stream's ring (the prompt's length)
    if (self.ranks) |r| try r.forward(@TypeOf(self.tri()), self.tri(), &l.seq, ids[at..stop], hooks, ids.len) else {
        var mine = hooks;
        mine.marks = marks;
        try self.engine.forward(@TypeOf(self.tri()), self.tri(), &l.seq, ids[at..stop], mine);
    }
    try dr.prompt(self.stream, &l.slot.?, at, stop - at, ids.len);
}

/// On by default: at --tp 2, queue DFlash2 before keepMany and sync only on DFlash2's download event so GPU DeltaNet
fn overlapOn() bool {
    return true;
}

/// A round's draft requests: each stream's kept rows rolled back to and fed to its context, then its 7 drafts cut to
pub fn draft(self: anytype, requests: []const be.DraftRequest) !void {
    const dr = self.dflash.?;
    const draft_t0 = pipe_time.nowNs();
    defer lanes_draft.depthLog(self, requests); // TF_FLASHNEXT_DEPTH_LOG=1: drafts a stream got by round width, as the
    const rule = lanes_draft.rule(self, requests.len);
    var positions: u64 = 0;
    for (requests) |r| positions += r.position;
    const plain = dr.plain.holds(requests.len, positions);
    const suffix_on = suffixEnabled();
    const rate_guard_on = self.engine.offloadRateGuardEnabled();
    const row_cost = dr.explicit_row_cost orelse rowCostFor(requests.len);
    const skip_plain = plain and dr.skip_ingest;
    const check_adaptive = !plain and dr.skip_ingest and dr.plain_acc_min > 0.0 and
        requests.len >= df.plain_streams and requests.len <= df.MAX_S and
        dr.plain.context > 0 and positions >= @as(u64, dr.plain.context) * requests.len;
    dr.asks += 1;
    dr.plain_asks += @intFromBool(plain);
    plainLog(dr, requests.len, positions, plain);
    // TF_FLASHNEXT_WINDOW_FAST at --tp 2: every request's rollback to rank 1 in one frame, before or overlapped with DF
    const together = self.ranks != null and fast.on();
    const overlap = together and overlapOn() and requests.len <= df.MAX_S;
    if (together and !overlap) try keepsTogether(self, requests);
    var reqs: [df.MAX_S]df.Req = undefined;
    var outs: [df.MAX_S][df.BLOCK - 1]u32 = undefined;
    var probs: [df.MAX_S][df.BLOCK - 1]f64 = undefined;
    var tree_outs: [tree_mod.max_tree_nodes]tree_mod.NodeOut = undefined;
    var which: [df.MAX_S]usize = undefined;
    var counts: [df.MAX_S]usize = undefined;
    var stops: [df.MAX_S]f64 = undefined;
    var n: usize = 0;
    var all_had_rows = requests.len > 0;
    var acc_sum: f64 = 0.0;
    const can_tree_gpu = requests.len == 1 and !plain and self.ranks == null and self.engine.fitq != null and self.engine.batch_k.forms.gdn_state_dtype == .fp32 and dr.world == 1 and dr.pred_dev != 0 and dr.succ_dev != 0;
    const tree_cap = if (can_tree_gpu) tree_mod.autoTreeNodes(self.engine.driver, self.engine.batch_k.sms, true, false) else 0;
    for (requests, 0..) |r, ri| {
        if (r.lanes != null) return error.TreesNotBuilt;
        const l = try self.lane(r.stream);
        const d = if (l.draft) |*x| x else return error.NoDraftHead;
        var kept: usize = 0;
        var anchor: u32 = undefined;
        var fed: usize = l.seq.fed;
        if (r.rows) |path| {
            if (path.len == 0 or r.follow.len < path.len) return error.PositionMismatch;
            const is_prefix = tree_mod.isPrefixPath(path);
            if (d.tree_open) {
                try self.ops().keepTree(&l.seq, d, path);
                fed = l.seq.fed;
            } else if (!is_prefix) {
                if (d.open or l.seq.fed != d.fed0 + path.len) return error.TreesNotBuilt;
                fed = l.seq.fed;
            } else if (overlap) {
                if (path.len > d.rows) return error.CannotRewind;
                fed = d.fed0 + path.len;
            } else if (!together) {
                // the window's kept rows: rollback is idempotent, so a later keep finds it done
                try self.ops().rollback(&l.seq, d, path.len);
                fed = l.seq.fed;
            }
            kept = path.len;
            anchor = r.follow[path.len - 1];
            if (suffix_on and l.suffix_last_proposed > 0) {
                const accepted = path.len - 1;
                l.suffix_policy.observe(l.suffix_last_match, l.suffix_last_proposed, accepted);
                l.suffix_req_accepted += accepted;
                l.suffix_last_match = 0;
                l.suffix_last_proposed = 0;
            } else if (l.chain.n > 0) {
                l.suffix_policy.resetWideStreak();
                const accepted = path.len - 1;
                const acc_f: f32 = @floatFromInt(accepted);
                l.acc_ema = 0.7 * l.acc_ema + 0.3 * acc_f;
                const prop_f: f32 = @floatFromInt(l.chain.n);
                l.df_proposed_ema = 0.7 * l.df_proposed_ema + 0.3 * prop_f;
                if (!l.chain.is_tree) dr.policy.observeChances(l.chain.probs[0..l.chain.n], accepted);
            }
            if (rate_guard_on) {
                l.rate_guard.enable();
                if (l.last_round_ns > 0 and draft_t0 > l.last_round_ns) {
                    const round_ms = @as(f64, @floatFromInt(draft_t0 - l.last_round_ns)) / 1_000_000.0;
                    l.rate_guard.observe(kept, l.last_drafted_k, round_ms);
                }
                l.last_round_ns = draft_t0;
            }
        } else {
            all_had_rows = false;
            if (d.open and !together) {
                try self.ops().rollback(&l.seq, d, d.rows);
                fed = l.seq.fed;
            } else if (d.open and overlap) {
                fed = d.fed0 + d.rows;
            }
            anchor = self.value(r.first orelse return error.NoFirstToken);
            l.acc_ema = 3.0;
            l.df_proposed_ema = 5.0;
            l.suffix_last_match = 0;
            l.suffix_last_proposed = 0;
            if (rate_guard_on) {
                l.rate_guard.enable();
                l.rate_guard.reset();
                l.last_drafted_k = 0;
                l.last_round_ns = draft_t0;
            }
        }
        if (r.position != fed + 1) return error.PositionMismatch;
        acc_sum += @as(f64, l.acc_ema);
        l.chain.n = 0;
        l.chain.is_tree = false;
        l.suffix_n = 0;
        l.suffix_q = 0.0;
        if (skip_plain) {
            // Skip drafter KV ingest & block pass on plain rounds; restart ring cleanly if concurrency later drops.
            if (l.slot) |*sl| {
                sl.from = @intCast(fed);
                sl.v_rows = 0;
            }
            continue;
        }
        // at most its depth, the cache's room and 7 (adaptive MoE cap per stream)
        const room = l.seq.cap - fed - 1;
        var base_k = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rule.greedy)), @min(room, df.BLOCK - 1));
        if (dr.max_draft_c4 > 0 and requests.len >= 4) base_k = @min(base_k, dr.max_draft_c4);
        if (rate_guard_on) base_k = @intCast(l.rate_guard.maxDraftCap(base_k));
        const base_stop = lanes_draft.stopFor(self, rule, r.stream.sampling);
        const eff: DraftCap = if (dr.use_legacy_stop and !plain and base_k > 2 and base_stop < 0 and !mtp.isSampled(r.stream.sampling))
            adaptiveCap(l.acc_ema, base_k, base_stop, requests.len)
        else
            .{ .k = base_k, .stop = base_stop };
        var use_suffix = false;
        if (suffix_on) {
            dr.suffix_rounds += 1;
            l.suffix_req_rounds += 1;
            if (l.suffix == null) {
                l.suffix = try drafts.SuffixIndex.init(
                    self.gpa,
                    drafts.SuffixIndex.DEFAULT_MIN_MATCH,
                    drafts.SuffixIndex.DEFAULT_MAX_MATCH,
                    drafts.SuffixIndex.DEFAULT_CAPACITY_TOKENS,
                );
            }
            const sx = &l.suffix.?;
            const ctx = r.stream.context.items;
            const prefix_len = @min(ctx.len, fed + 1);
            try sx.sync(self.gpa, ctx[0..prefix_len]);
            if (sx.size() == fed) try sx.appendOne(self.gpa, anchor);
            if (!plain and r.depth > 0 and room >= 2) {
                const draft_room_i = r.stream.draftRoom();
                const stream_room: usize = if (draft_room_i > 1) @intCast(draft_room_i - 1) else 0;
                // a lone stream's copy may fill the load's window, unless its draws read whole rows on the host (a grammar, or a top_k past the card's)
                const wide_cap = @max(mtp.window(), mtp.lone_rows);
                const wide = requests.len == 1 and wide_cap > mtp.base_rows and (!mtp.isSampled(r.stream.sampling) or @import("cuda_mtp_draw.zig").usable(r.stream.sampling.?)) and r.stream.grammar == null;
                const suffix_cap: usize = if (wide) wide_cap - 1 else if (requests.len == 1) (mtp.base_rows - 1) else mtp.max_chain;
                const max_suf = @min(@min(room, suffix_cap), stream_room);
                if (max_suf >= 2) {
                    var suf_buf: [mtp.wide_rows - 1]u32 = undefined;
                    const prop = sx.propose(suf_buf[0..max_suf]);
                    if (prop.count >= 2) {
                        const is_gb10_multi = (dr.sm_major == 12 and dr.sm_minor == 1 and requests.len > 1);
                        const rc = if (dr.explicit_row_cost) |erc| erc else (row_cost orelse default_row_cost);
                        const suf_ratio = if (is_gb10_multi) drafts.SuffixPolicy.GB10_DRAFT_COST_RATIO else drafts.SuffixPolicy.BASE_DRAFT_COST_RATIO;
                        // the shipped rule decides up to its own widest window; a copy it grants in full may then run on
                        const own_k = l.suffix_policy.chooseSuffixLenFor(
                            prop.match_len,
                            if (wide) @min(prop.count, mtp.base_rows - 1) else prop.count,
                            rc,
                            l.acc_ema,
                            l.df_proposed_ema,
                            requests.len,
                            suf_ratio,
                            is_gb10_multi,
                        );
                        const suf_k = if (wide and own_k == mtp.base_rows - 1) blk: {
                            const avail_cap = if (mtp.window() > mtp.base_rows) prop.count else if (l.suffix_policy.full_copy_streak > 0) @min(prop.count, loneRows(self, l) - 1) else own_k;
                            break :blk l.suffix_policy.widenCopy(own_k, prop.match_len, avail_cap, wideRowCost(dr.sm_minor));
                        } else own_k;
                        if (suf_k >= 2) {
                            const q = l.suffix_policy.lookupRate(prop.match_len);
                            @memcpy(l.suffix_tokens[0..suf_k], suf_buf[0..suf_k]);
                            l.suffix_n = suf_k;
                            l.suffix_q = q;
                            l.suffix_last_match = prop.match_len;
                            l.suffix_last_proposed = suf_k;
                            dr.suffix_hits += 1;
                            dr.suffix_tokens_proposed += suf_k;
                            l.suffix_req_hits += 1;
                            l.suffix_req_proposed += suf_k;
                            use_suffix = true;
                        }
                    }
                }
            }
        }
        counts[n] = if (plain or use_suffix) 0 else eff.k;
        stops[n] = eff.stop;
        const use_tree = tree_cap > 0 and counts[n] >= 2 and room >= 2 and !mtp.isSampled(r.stream.sampling) and r.stream.grammar == null and l.seq.media == null and l.seq.pg().pt == 0;
        const max_tree: u8 = if (use_tree) @intCast(@min(tree_cap, room)) else 0;
        reqs[n] = .{
            .slot = &l.slot.?,
            .pos = @intCast(fed),
            .n = kept,
            .anchor = anchor,
            .propose = counts[n] > 0,
            .depth = @intCast(counts[n]),
            .out = &outs[n],
            .probs = &probs[n],
            .path = r.rows,
            .tree_nodes = max_tree,
            .tree_branch = if (use_tree) @intCast(tree_mod.treeBranch()) else 4,
            .tree_out = if (use_tree) &tree_outs else null,
        };
        which[n] = ri;
        n += 1;
        if (n == df.MAX_S and !overlap and !check_adaptive) {
            dr.last_skip_plain = false;
            try pass(self, dr, requests, reqs[0..n], which[0..n], counts[0..n], stops[0..n], false, draft_t0, false);
            n = 0;
        }
    }
    if (skip_plain) {
        dr.last_skip_plain = true;
        dr.adaptive_plain_streak = 0;
        if (overlap) try keepsTogether(self, requests);
        dr.last_verify_ms = 0.0;
        return;
    }
    if (check_adaptive) {
        const mean_acc = acc_sum / @as(f64, @floatFromInt(requests.len));
        if (mean_acc < dr.plain_acc_min) {
            if (dr.plain_probe_period > 0 and dr.adaptive_plain_streak + 1 >= dr.plain_probe_period) {
                dr.adaptive_plain_streak = 0;
            } else {
                dr.adaptive_plain_streak += 1;
                dr.plain_asks += 1;
                dr.last_skip_plain = true;
                for (reqs[0..n]) |q| {
                    q.slot.from = q.pos;
                    q.slot.v_rows = 0;
                }
                if (overlap) try keepsTogether(self, requests);
                dr.last_verify_ms = 0.0;
                return;
            }
        } else {
            dr.adaptive_plain_streak = 0;
        }
    } else if (!plain) {
        dr.adaptive_plain_streak = 0;
    }
    dr.last_skip_plain = false;
    const can_time = !plain and all_had_rows and n == requests.len;
    try pass(self, dr, requests, reqs[0..n], which[0..n], counts[0..n], stops[0..n], overlap, draft_t0, can_time);
}

/// Basalt expected-throughput verify row cost for c=1 (`df2_row_cost = 0.035`).
pub const default_row_cost: f64 = 0.035;

/// Choose how many drafts `k in 0..probs.len` to verify (`T = k + 1` verify rows) to maximize
/// expected tokens per unit verify time: `(1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i) / (1 + row_cost * k)`.
pub fn chooseDraftCount(probs: []const f64, row_cost: f64) usize {
    if (probs.len == 0) return 0;
    const rc = @max(0.0, row_cost);
    var best_k: usize = 0;
    var best_rate: f64 = 1.0;
    var expected: f64 = 1.0;
    var joint: f64 = 1.0;
    for (probs, 1..) |p, k| {
        const clamped = if (std.math.isFinite(p)) std.math.clamp(p, 0.0, 1.0) else 0.0;
        joint *= clamped;
        expected += joint;
        const rate = expected / (1.0 + rc * @as(f64, @floatFromInt(k)));
        if (rate >= best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Expected-throughput `row_cost` for DFlash2, or `null` when the user explicitly set `TF_FLASHNEXT_CONFIDENCE`
/// (without `TF_DFLASH2_ROW_COST`) to request legacy `mtp.Stop` ablation.
pub fn rowCostFor(batch_lanes: usize) ?f64 {
    if (std.c.getenv("TF_DFLASH2_ROW_COST")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) {
            if (std.fmt.parseFloat(f64, txt)) |v| {
                if (std.math.isFinite(v) and v >= 0.0) return v;
            } else |_| {}
        }
    }
    if (std.c.getenv("TF_FLASHNEXT_CONFIDENCE")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) return null;
    }
    const extra: f64 = @floatFromInt(if (batch_lanes > 1) batch_lanes - 1 else 0);
    return default_row_cost * (1.0 + 0.25 * extra);
}

const DraftCap = struct { k: usize, stop: f64 };

fn adaptiveCap(ema: f32, base_k: usize, base_stop: f64, batch_lanes: usize) DraftCap {
    // At 1u preserve baseline K and stop threshold (zero regression on any 1u prompt).
    if (batch_lanes <= 1) return .{ .k = base_k, .stop = base_stop };
    // Batched (>= 2u): prune low-acceptance streams' wasted draft rows while keeping K >= 4 to protect tail stragglers.
    if (ema < 1.00) return .{ .k = @min(base_k, 4), .stop = @min(base_stop, -0.60) };
    if (ema < 2.00) return .{ .k = @min(base_k, 5), .stop = @min(base_stop, -0.55) };
    if (ema < 2.80) return .{ .k = @min(base_k, 6), .stop = @min(base_stop, -0.50) };
    return .{ .k = base_k, .stop = base_stop };
}

/// --tp 2: each request's window kept as its loop would keep it (the request's kept path, or a whole open window), all
fn keepsTogether(self: anytype, requests: []const be.DraftRequest) !void {
    const max = 32;
    var seqs: [max]*@import("cuda_prompt.zig").Seq = undefined;
    var ds: [max]*mtp.Draft = undefined;
    var counts: [max]usize = undefined;
    var n: usize = 0;
    for (requests) |r| {
        if (r.lanes != null) return error.TreesNotBuilt;
        const l = try self.lane(r.stream);
        const d = if (l.draft) |*x| x else return error.NoDraftHead;
        const count = if (r.rows) |path| path.len else if (d.open) d.rows else continue;
        if (n == max) {
            try self.ranks.?.keepMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], counts[0..n]);
            n = 0;
        }
        seqs[n] = &l.seq;
        ds[n] = d;
        counts[n] = count;
        n += 1;
    }
    if (n > 0) try self.ranks.?.keepMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], counts[0..n]);
}

/// TF_FLASHNEXT_DEPTH_LOG=2: one line a draft call, beside the verify passes' (cuda_lanes_verify.zig): its wall time
fn plainLog(dr: *const df.Drafter, streams: usize, positions: u64, plain: bool) void {
    const v = std.c.getenv("TF_FLASHNEXT_DEPTH_LOG") orelse return;
    if (!std.mem.eql(u8, std.mem.span(v), "2")) return;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &ts);
    const ms = @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
    const mean = if (streams > 0) positions / streams else 0;
    std.log.info("dflash2 draft call: t {d} streams {d} mean context {d} plain {d}; plain calls {d} of {d}", .{ ms, streams, mean, @intFromBool(plain), dr.plain_asks, dr.asks });
}

/// One drafter call (a block pass for the proposing streams), then each one's chain of its count, cut by the policy.
fn pass(self: anytype, dr: *df.Drafter, requests: []const be.DraftRequest, reqs: []const df.Req, which: []const usize, counts: []const usize, stops: []const f64, overlap: bool, draft_t0: u64, can_time: bool) !void {
    if (reqs.len == 0) {
        if (overlap) try keepsTogether(self, requests);
        return;
    }
    if (self.ranks) |r| try callRank(self, r, dr, requests, reqs, which);
    if (overlap) {
        var chosen: [df.MAX_S]df.Req = undefined;
        const pending = try dr.draftBegin(@TypeOf(self.tri()), self.engine, self.tri(), reqs, &chosen);
        try keepsTogether(self, requests);
        try dr.draftFinish(pending);
    } else {
        try dr.draft(@TypeOf(self.tri()), self.engine, self.tri(), reqs);
    }
    if (can_time and dr.last_verify_ms > 0.0 and dr.last_verify_round == dr.rounds and dr.last_verify_streams == requests.len and !dr.last_verify_had_plain_only and dr.last_verify_rows <= df.BLOCK * requests.len) {
        const draft_ms = @as(f64, @floatFromInt(pipe_time.nowNs() -| draft_t0)) / 1_000_000.0;
        const round_ms = dr.last_verify_ms + draft_ms;
        const t_avg = @max(@as(usize, 1), @min(df.BLOCK, (dr.last_verify_rows + requests.len / 2) / requests.len));
        dr.policy.observeTime(requests.len, t_avg, round_ms);
        if (dr.policy_log and (dr.policy.total_obs == 16 or dr.policy.total_obs % 32 == 0)) dr.policy.logSummary(requests.len);
    }
    dr.last_verify_ms = 0.0;
    for (reqs, which, counts, stops) |q, ri, count, stop_c| {
        const r = requests[ri];
        const l = try self.lane(r.stream);
        if (!q.propose) {
            l.last_drafted_k = 0;
            continue;
        }
        if (q.tree_nodes > 0) if (q.tree_out) |tout| {
            const tn: usize = q.tree_nodes;
            var jprobs: [tree_mod.max_tree_nodes]f64 = undefined;
            for (0..tn) |j| jprobs[j] = @as(f64, tout[j].joint_prob);
            const raw_n = tree_mod.chooseTreeCount(jprobs[0..tn], tree_mod.treeRowCost(tree_mod.loneTreeRowCost(dr.sm_major, dr.sm_minor, dr.sms, requests.len)), tn);
            const keep_n = if (tree_mod.treeBucketOn()) tree_mod.bucketTreeNodes(raw_n, tn) else raw_n;
            for (0..keep_n) |j| {
                l.chain.tokens[j] = tout[j].token;
                l.chain.parents[j] = tout[j].parent;
                l.chain.joint_probs[j] = @as(f64, tout[j].joint_prob);
                l.chain.probs[j] = @as(f64, tout[j].own_prob);
            }
            l.chain.n = keep_n;
            l.chain.is_tree = keep_n > 0;
            l.last_drafted_k = @intCast(@min(keep_n, 255));
            continue;
        };
        if (dr.use_legacy_stop) {
            var stop: mtp.Stop = .{ .c = stop_c };
            for (0..count) |j| {
                const t = stop.take(j, q.probs[j]);
                if (!t.propose) break;
                l.chain.tokens[l.chain.n] = q.out[j];
                l.chain.probs[l.chain.n] = q.probs[j];
                l.chain.n += 1;
                if (!t.more) break;
            }
            l.last_drafted_k = l.chain.n;
            continue;
        }
        const keep_n = if (dr.explicit_row_cost) |rc|
            chooseDraftCount(q.probs[0..count], rc)
        else switch (dr.policy_mode) {
            .empirical => dr.policy.chooseDrafts(requests.len, q.probs[0..count]),
            .rowcost => chooseDraftCount(q.probs[0..count], df.policy_mod.smRowCostFor(dr.sm_major, dr.sm_minor, dr.sms, requests.len)),
            .legacy => chooseDraftCount(q.probs[0..count], default_row_cost * (1.0 + 0.25 * @as(f64, @floatFromInt(if (requests.len > 1) requests.len - 1 else 0)))),
        };
        for (0..keep_n) |j| {
            l.chain.tokens[l.chain.n] = q.out[j];
            l.chain.probs[l.chain.n] = q.probs[j];
            l.chain.n += 1;
        }
        l.last_drafted_k = l.chain.n;
    }
}

test "DFlash2 expected-throughput policy keeps prose chains that -0.4 truncated and keeps all 7 on high confidence" {
    const prose = [_]f64{ 0.65, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30 };
    try std.testing.expectEqual(@as(usize, 4), chooseDraftCount(&prose, default_row_cost));
    const code = [_]f64{ 0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80 };
    try std.testing.expectEqual(@as(usize, 7), chooseDraftCount(&code, default_row_cost));
    const low = [_]f64{ 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02 };
    try std.testing.expectEqual(@as(usize, 0), chooseDraftCount(&low, default_row_cost));
    try std.testing.expectEqual(@as(usize, 7), chooseDraftCount(&prose, 0.0));
    try std.testing.expectEqual(@as(usize, 0), chooseDraftCount(&.{}, default_row_cost));
}

test "DFlash2 hybrid suffix fallback defaults strictly OFF unless TF_DFLASH2_SUFFIX=1" {
    // Unless explicitly enabled by the test harness environment, default serving & benchmark mode keeps suffix OFF.
    if (std.c.getenv("TF_DFLASH2_SUFFIX") == null) {
        try std.testing.expect(!suffixEnabled());
    }
    if (std.c.getenv("TF_DFLASH2_SUFFIX_LOG") == null) {
        try std.testing.expect(!suffixLogEnabled());
    }
}

/// --tp 2: rank 0's drafter call to rank 1, sent before its own block pass (the two passes meet in its top-16 gather),
fn callRank(self: anytype, r: anytype, dr: *const df.Drafter, requests: []const be.DraftRequest, reqs: []const df.Req, which: []const usize) !void {
    var blocks: [df.MAX_S][df_frame.block_bytes]u8 = undefined;
    for (reqs, which, blocks[0..reqs.len]) |q, ri, *b| {
        const l = try self.lane(requests[ri].stream);
        df_frame.pack(df_frame.describe(dr.rounds, q, l.seq.rank_id), b);
    }
    try r.drafterCall(blocks[0..reqs.len]);
}
