//! The head's work over a sequence: chunked prompt passes, its forward and chains, verify windows and rollbacks.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const mtp = @import("cuda_mtp.zig");
const plan = @import("cuda_mtp_plan.zig");
const roll = @import("cuda_mtp_roll.zig");
const pieces = @import("cuda_mtp_pieces.zig");
const draw = @import("cuda_mtp_draw.zig");
const verifyTail = @import("cuda_mtp_tail.zig").verifyTail;
const module = @This();

/// One group of lanes in the batched head's pass: the lanes' drafts, their rows and whether the head scores.
const Group = struct {
    ds: []const *Draft,
    nexts: []const []const u32,
    rows: []const u64,
    scores: bool,
};

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const vocab = wt.vocab;
const eps = wt.eps;
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const state_n = wt.state_n;
const out_sk = wt.out_sk;
const kv_heads = wt.kv_heads;
const head_dim = wt.head_dim;
const index_dim = wt.index_dim;
const ple_tail_n = wt.ple_tail_n;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const max_chain = mtp.max_chain;
const proj_bytes = mtp.proj_bytes;
const fc_sk = mtp.fc_sk;
const piece_rows = mtp.piece_rows;
const pss_n = mtp.pss_n;
/// Streams one batched head pass drafts for at most.
pub const max_lanes: usize = 16;
const Head = mtp.Head;
const Draft = mtp.Draft;
const Chain = mtp.Chain;
const Pick = mtp.Pick;
const Sampling = mtp.Sampling;
const promote = mtp.promote;

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// A lane of the head's grouped pass: its draft's cache and pages at its length, as the lone head's pass reads them.
pub fn headLane(d: *Draft, rows: usize, score_rows: u64) batch.Lane {
    return .{ .seq = .{ .media = null, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows }, .pos = d.len, .rows = rows };
}

fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    if (n == 0) return;
    const d = stream.d;
    try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

fn download(stream: cuda.Stream, dst: []u8, src: u64) !void {
    const d = stream.d;
    try stream.synchronize();
    try cuda.memory.download(d, src, std.mem.sliceAsBytes(dst)[0..dst.len]);
}

/// An owner can mirror main-model mutations to a peer without exposing device pointers on the control wire.
pub const Main = struct {
    ptr: *anyopaque,
    forward: *const fn (*anyopaque, *prompt.Seq, []const u32, batch.Hooks) anyerror!void,
    verify: *const fn (*anyopaque, *prompt.Seq, *Draft, []const u32) anyerror!void,
    rollback: *const fn (*anyopaque, *prompt.Seq, *Draft, usize) anyerror!void,
};

/// The head's work over a sequence: prompt pass, verify windows, rollback, forward and chains; `Tri` launches kernels.
pub fn Ops(comptime Tri: type) type {
    return struct {
        e: *prompt.Engine,
        tri: Tri,
        h: *Head,
        main: ?Main = null,
        /// Where a verify's rows' DFlash2 taps go (the drafter's next rows), when DFlash2 drafts.
        taps: ?@import("dflash_taps.zig").Taps = null,
        /// Optional read-only DFly2-QSA QSA-index + final hidden capture hook when DFly2-QSA drafts.
        dfly2: ?@import("dfly2_qsa_capture.zig").CaptureHook = null,
        /// Rows available in both shared verify outputs (logits and taps).
        shared_rows: usize = 0,
        /// The shared rounds' score slab, `mtp.wide_rows` rows of it, for a lone window past a stream's own (0: none).
        wide_scores: u64 = 0,
        /// The load's wide-window buffers (cuda_mtp_wide.zig), for a lone window past the served one on shared-wide loads (GB10).
        wide: ?*mtp.Wide = null,

        const Self = @This();

        fn forwardMain(o: Self, seq: *prompt.Seq, ids: []const u32, hooks: batch.Hooks) !void {
            if (o.main) |m| return m.forward(m.ptr, seq, ids, hooks);
            return o.e.forward(Tri, o.tri, seq, ids, hooks);
        }

        pub fn stream(o: Self) cuda.Stream {
            return o.e.stream.*;
        }

        /// Prompt rows [at, stop): the pass (keeping `marks` on its way) and its streams, then the head over the rows.
        pub fn prefillChunk(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark) !void {
            if (stop > d.cap or stop <= at or stop - at > d.rows_cap) return error.PromptTooLong;
            if (seq.fed != at or d.len != at or d.drafted != 0 or d.pending != 0) return error.PositionMismatch;
            d.media = if (seq.media) |*m| m.view() else null;
            const last = stop == ids.len;
            try o.forwardMain(seq, ids[at..stop], .{ .logits = if (last) .last else .none, .streams = d.streams.ptr, .prompt = true, .marks = marks });
            const head_to = @min(stop, ids.len - 1);
            if (head_to > at) try o.forwardPrefill(d, ids[at + 1 .. head_to + 1], d.streams.ptr);
            if (last) d.prompt_last = d.streams.ptr + (stop - 1 - at) * o.e.heads.wide() * 2;
        }

        /// The whole prompt a chunk of the engine's rows at a time, from an empty head cache.
        pub fn prefill(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
            d.reset();
            var at: usize = 0;
            while (at < ids.len) {
                const stop = @min(ids.len, at + @min(o.e.chunk, d.rows_cap));
                try o.prefillChunk(seq, d, ids, at, stop, .{ .{}, .{} });
                at = stop;
            }
        }

        /// A prompt head: scores and the last proposal row are unread; the opt-in keeps only its caches.
        fn forwardPrefill(o: Self, d: *Draft, next: []const u32, rows: u64) !void {
            return o.forwardHeadImpl(d, next, rows, false, mtp.prefillLean());
        }
        /// The head over `next.len` rows of streams `rows`: cache at d.len, last row in d.out, scores in d.dlogits.
        pub fn forwardHead(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool) !void {
            return o.forwardHeadImpl(d, next, rows, scores, false);
        }

        fn forwardHeadImpl(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool, lean: bool) !void {
            std.debug.assert(!lean or !scores);
            const e = o.e;
            const tri = o.tri;
            const h = o.h;
            if (next.len == 0) return;
            try e.joinRollback();
            if (d.len + next.len > d.cap) return error.PromptTooLong;
            const want = if (lean) plan.reservePrefillRows(next.len) else plan.reserveRows(next.len);
            const s = try e.reserve(want);
            const piece = if (lean)
                plan.prefillPiece(s.cap)
            else
                @max(@as(usize, 1), @min(piece_rows, s.cap / 2));
            // the engine's block scores (the passes share one stream), for rows past 2,048 keys of the head's cache
            const score_rows = if (lean) 0 else try e.reserveScores(d.cap, piece);
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = tri,
                .k = &e.batch_k,
                .s = s,
                .m = .{ .table = e.table.view(), .layers = (&h.layer)[0..1], .mixer = h.mixer, .head = h.draft, .ngram = &e.ngram },
                .seq = .{ .media = d.media, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows },
                .hooks = .{ .logits = .none },
            };
            var at: usize = 0;
            while (at < next.len) {
                const m = @min(piece, next.len - at);
                p.rows = m;
                p.pos0 = d.len;
                try p.stage(next[at..][0..m]);
                const one: pieces.Piece(Self, batch.Pass(Tri)) = .{ .o = o, .p = &p, .d = d, .input = rows + at * o.e.heads.wide() * 2, .m = m, .last = at + m == next.len, .score = at + m == next.len and scores, .kv_only = lean };
                try pieces.runPiece(one, score_rows);
                d.len += m;
                at += m;
            }
        }

        /// Python draft.absorb: the chain's entries trimmed, then the kept rows (main streams `rows`, next tokens).
        pub fn absorb(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool) !void {
            if (d.drafted > 0) {
                d.len -= d.drafted;
                d.drafted = 0;
            }
            try o.forwardHead(d, next, rows, scores);
        }

        /// The draft at `position` and its temperature-1 probability (Python Engine.sample_draft).
        pub fn pick(o: Self, d: *Draft, position: u64, sm: ?Sampling) !Pick {
            return @import("cuda_draft_draw.zig").single(o.h, o.stream(), o.e.gpa, d, position, sm, o.h.draw_batch.on and o.main == null);
        }

        /// One shared verify group completes its reductions before drawing in stream order.
        pub fn drawsMany(o: Self, scores: u64, ds: []const *Draft, sms: []const ?Sampling, masks: []const []const u32, outs: []const []u32) !void {
            return @import("cuda_draw_batch.zig").drawsMany(o.h, o.stream(), o.e.gpa, scores, ds, sms, masks, outs);
        }

        /// Python decode.draft: absorb the kept rows, then chain up to `count` drafts under mtp.Stop, the first kept.
        pub fn draft(o: Self, d: *Draft, next: []const u32, rows: u64, position: u64, count: usize, sm: ?Sampling, confidence: f64, out: *Chain) !void {
            out.n = 0;
            try o.absorb(d, next, rows, count > 0);
            var stop: mtp.Stop = .{ .c = confidence };
            var j: usize = 0;
            while (j < @min(count, max_chain)) : (j += 1) {
                const got = try o.pick(d, position + j, sm);
                const t = stop.take(j, got.prob);
                if (!t.propose) break;
                out.tokens[out.n] = got.token;
                out.probs[out.n] = got.prob;
                out.n += 1;
                if (!t.more) break;
                if (j + 1 < count) {
                    try o.forwardHead(d, &.{got.token}, d.out.ptr, true);
                    d.drafted += 1;
                }
            }
        }

        /// forwardHead over several drafts in one pass, a lane each: every row's ops and sums as a lone forwardHead's.
        pub fn forwardHeadMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, scores: bool) !void {
            const e = o.e;
            const n_l = ds.len;
            if (n_l == 0) return;
            try e.joinRollback();
            var total: usize = 0;
            var cap: usize = 0;
            for (ds, nexts) |d, nx| {
                if (nx.len == 0 or nx.len > piece_rows or d.media != null) return error.UnexpectedTensor;
                if (d.len + nx.len > d.cap) return error.PromptTooLong;
                total += nx.len;
                cap = @max(cap, d.cap);
            }
            if (n_l > max_lanes) return error.UnexpectedTensor;
            // the head's plan: the admitted capacity bounds the pass's rows, so the head never grows the shared scratch
            const pl = plan.plan(e.admittedRows(), total);
            const s = try e.reserve(pl.pass_rows);
            // the engine's block scores, priced to the piece (the single-stream head's rule)
            const score_rows = try e.reserveScores(cap, pl.score_rows);
            // the lanes in groups whose rows fit the piece
            var lane_rows: [max_lanes]usize = undefined;
            for (nexts, 0..) |nx, i| lane_rows[i] = nx.len;
            var group_sizes: [max_lanes]usize = undefined;
            const n_groups = plan.groups(lane_rows[0..n_l], pl.piece, group_sizes[0..]);
            var at: usize = 0;
            for (group_sizes[0..n_groups]) |g| {
                try o.headGroup(.{ .ds = ds[at..][0..g], .nexts = nexts[at..][0..g], .rows = rows[at..][0..g], .scores = scores }, s, score_rows);
                at += g;
            }
        }

        /// One group of lanes' rows in one pass: the head's rows beside the others', each lane's last row its own.
        fn headGroup(o: Self, group: Group, s: *batch.Scratch, score_rows: u64) !void {
            const e = o.e;
            const tri = o.tri;
            const h = o.h;
            const ds = group.ds;
            const nexts = group.nexts;
            const n_l = ds.len;
            var total: usize = 0;
            var lane_buf: [max_lanes]batch.Lane = undefined;
            var ids_buf: [max_lanes * piece_rows]u32 = undefined;
            var at: usize = 0;
            for (ds, nexts, 0..) |d, nx, i| {
                total += nx.len;
                lane_buf[i] = headLane(d, nx.len, score_rows);
                @memcpy(ids_buf[at..][0..nx.len], nx);
                at += nx.len;
            }
            if (total > s.cap) return error.UnexpectedTensor;
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = tri,
                .k = &e.batch_k,
                .s = s,
                .m = .{ .table = e.table.view(), .layers = (&h.layer)[0..1], .mixer = h.mixer, .head = h.draft, .ngram = &e.ngram },
                .seq = lane_buf[0].seq,
                .hooks = .{ .logits = .none },
                .lanes = lane_buf[0..n_l],
            };
            p.rows = total;
            p.pos0 = 0;
            p.pending = null;
            try p.stage(ids_buf[0..total]);
            try pieces.runGroup(pieces.Group(Self, batch.Pass(Tri), Group){ .o = o, .p = &p, .group = group, .total = total }, score_rows);
            for (ds, nexts) |d, nx| d.len += nx.len;
        }

        /// Draft several lanes through the shared operator loop.
        pub fn draftMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, sms: []const ?Sampling, confidences: []const f64, outs: []const *Chain) !void {
            return module.draftMany(o, ds, nexts, rows, counts, positions, sms, confidences, outs);
        }

        /// One forward over the window `ids` from seq.fed: each row's scores in d.logits, its streams in d.streams.
        pub fn verify(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
            return o.verifyPick(seq, d, ids, null, false);
        }

        /// Tree verify over `ids` with row-indexed `parents` (`parents[0] == -1`, `0 <= parents[r] < r`).
        /// Leaves `seq.state`, `seq.conv`, `seq.tail` untouched until `keepTree` commits the winning path.
        pub fn verifyTree(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, parents: []const i32) !void {
            if (o.main != null) return error.TreesNotBuilt;
            if (o.dfly2 != null) return error.DFly2QSATreesUnsupported;
            const n = ids.len;
            if (!mtp.rowsOk(n) or n > @import("cuda_tree.zig").max_rows or parents.len != n) return error.WindowTooWide;
            if (seq.fed + n > seq.cap) return error.PromptTooLong;
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            if (d.tree_open) return error.CannotRewind;
            d.settle(seq);
            try o.lendWide(d, false);
            if (d.log != null and d.pending > 0) try o.flushLate(seq, d);
            d.fed0 = seq.fed;
            d.rows = n;
            d.history = seq.history;
            d.wide_scores = 0;
            @memcpy(d.ids[0..n], ids);
            const hooks: batch.Hooks = .{
                .logits = .all,
                .logits_out = d.scores(),
                .keep = &d.keep,
                .streams = d.streams.ptr,
                .taps = o.taps,
                .host_logits = @import("cuda_batch_state.zig").verifyHostLogits(),
                .tree_parents = parents,
            };
            try verifyTail(o, seq, d, ids, hooks, true);
            d.open = false;
            d.tree_open = true;
        }

        /// Commit winning `path` from an open tree verify (idempotent once committed).
        pub fn keepTree(o: Self, seq: *prompt.Seq, d: *Draft, path: []const u32) !void {
            if (o.main != null) return error.TreesNotBuilt;
            if (!d.tree_open) return;
            if (path.len == 0 or path.len > d.rows or path[0] != 0) return error.CannotRewind;
            const e = o.e;
            const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
            const glue = o.tri.own orelse return error.NativeGlueRequired;
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
                _ = try e.batch_k.gdnSet(lw.heads);
                if (!lw.heads.eql(seq.heads)) return error.DraftHeads;
            };
            seq.fed = d.fed0 + path.len;
            var hist = d.history;
            for (path) |r| {
                if (r >= d.rows) return error.CannotRewind;
                hist = .{ hist[1], d.ids[r] };
            }
            seq.history = hist;
            try roll.keepTree(e, glue, s, seq, d, path);
            d.rows = path.len;
            d.open = false;
            d.tree_open = false;
            d.pending = 0;
            d.log_first = 0;
        }

        /// `verify` with optional two-card cross-card greedy head pick (`do_pick`, leader ids into `picks`).
        pub fn verifyPick(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, picks: ?[]u32, do_pick: bool) !void {
            return o.verifyHead(seq, d, ids, picks, do_pick, 0, false);
        }

        /// `verify` with optional two-card head reduction (greedy `do_pick` or sampled `topk_k` in `1..=256`).
        pub fn verifyHead(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, picks: ?[]u32, do_pick: bool, topk_k: u16, download_topk: bool) !void {
            if (!do_pick and topk_k == 0) if (o.main) |m| return m.verify(m.ptr, seq, d, ids);
            const tp2 = @import("cuda_tp2.zig");
            const n = ids.len;
            const lone = n > mtp.window(); // a lone stream's copy on a shared-wide load (GB10): lend the load's wide buffers
            if (if (lone) n > mtp.lone_rows or o.wide_scores == 0 or o.wide == null else !mtp.rowsOk(n)) return error.WindowTooWide;
            if (!lone and n > mtp.scoreRows(d.layout.rows) and o.wide_scores == 0) return error.WindowTooWide;
            if (seq.fed + n > seq.cap) return error.PromptTooLong;
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads; // its spares swap with the sequence's states
            if (do_pick) {
                if (o.e.tp2 == null or topk_k != 0) return error.UnexpectedTensor;
                if (picks) |pk| if (pk.len != n) return error.UnexpectedTensor;
            }
            if (topk_k != 0) {
                if (o.e.tp2 == null or topk_k > tp2.topk_max) return error.UnexpectedTensor;
            }
            d.settle(seq);
            try o.lendWide(d, lone);
            const keeps = try o.lateBefore(seq, d, n);
            d.fed0 = seq.fed;
            d.rows = n;
            d.history = seq.history;
            d.wide_scores = if (lone or n > mtp.scoreRows(d.layout.rows)) o.wide_scores else 0;
            @memcpy(d.ids[0..n], ids);
            const head_pick: u64 = if (do_pick) try o.e.pickPairs(n) else 0;
            const head_topk_buf: u64 = if (topk_k != 0) try o.e.topkBuf(n, topk_k) else 0;
            const hooks: batch.Hooks = .{
                .logits = .all,
                .logits_out = d.scores(),
                .keep = if (keeps) &d.keep else null,
                .streams = d.streams.ptr,
                .taps = o.taps,
                .dfly2 = o.dfly2,
                .host_logits = if (do_pick or topk_k != 0) false else @import("cuda_batch_state.zig").verifyHostLogits(),
                .head_pick = head_pick,
                .head_topk_buf = head_topk_buf,
                .head_topk_k = topk_k,
            };
            try verifyTail(o, seq, d, ids, hooks, keeps);
            d.open = keeps;
            if (do_pick) if (picks) |pk| {
                try o.e.round_ids.?.queuePairs(o.stream(), n);
                try o.e.complete();
                for (pk, o.e.round_ids.?.gotPairs(n)) |*id, pair| id.* = pair.id;
            };
            if (topk_k != 0 and download_topk) {
                try o.e.round_ids.?.queueTopk(o.stream(), 2 * tp2.topkLayout(n, topk_k).slab);
                try o.e.complete();
            }
        }

        /// Several streams' windows in one forward, each left as its `verify` leaves it; `out` takes all rows' scores.
        pub fn verifyMany(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64) !void {
            return o.verifyManyHead(seqs, ds, idss, out, null, false, 0, false);
        }

        /// `verifyMany` with optional two-card cross-card greedy head pick (`do_pick`, leader ids into `picks`).
        pub fn verifyManyPick(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64, picks: ?[]u32, do_pick: bool) !void {
            return o.verifyManyHead(seqs, ds, idss, out, picks, do_pick, 0, false);
        }

        /// `verifyMany` with optional two-card head reduction (greedy `do_pick` or sampled `topk_k` in `1..=256`).
        pub fn verifyManyHead(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64, picks: ?[]u32, do_pick: bool, topk_k: u16, download_topk: bool) !void {
            if (o.main != null) return error.UnsupportedRankOperation;
            try o.e.joinRollback();
            // every window refused before any stream's state moves
            for (seqs, idss, ds) |seq, ids, d| {
                if (!mtp.rowsOk(ids.len) or ids.len > mtp.scoreRows(d.layout.rows)) return error.WindowTooWide;
                if (seq.fed + ids.len > seq.cap) return error.PromptTooLong;
                if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            }
            const wins = try o.e.gpa.alloc(prompt.Engine.Window, seqs.len);
            defer o.e.gpa.free(wins);
            const fuse_ple = @import("cuda_batch_gdn_lanes.zig").rollbackStageOn();
            for (seqs, ds, idss, wins) |seq, d, ids, *w| {
                const n = ids.len;
                d.settle(seq);
                try o.lendWide(d, false);
                const keeps = try o.lateBefore(seq, d, n);
                d.fed0 = seq.fed;
                d.rows = n;
                d.history = seq.history;
                d.wide_scores = 0;
                @memcpy(d.ids[0..n], ids);
                if (keeps and !fuse_ple) try copyAsync(o.stream(), d.saved.ptr + d.layout.tail_at, seq.tail.ptr, ple_tail_n * o.e.heads.wide() * 2);
                w.* = .{ .seq = seq, .ids = ids, .keep = if (keeps) &d.keep else null, .streams = if (o.taps != null or o.dfly2 != null) 0 else d.streams.ptr, .logits = d.logits.ptr };
            }
            try @import("cuda_prompt_windows.zig").windowsHeadBoundedDfly2(o.e, Tri, o.tri, wins, out, o.taps, o.dfly2, picks, do_pick, topk_k, download_topk, o.shared_rows);
            var row0: usize = 0;
            for (ds, idss, wins) |d, ids, w| {
                const keeps = w.keep != null;
                if (keeps and !fuse_ple) try copyAsync(o.stream(), d.saved.ptr + d.layout.nrow_at, o.e.batch_s.?.ple_nrow + row0 * o.e.heads.wide() * 2, ids.len * o.e.heads.wide() * 2);
                d.open = keeps;
                row0 += ids.len;
            }
        }

        /// Several lanes' `rollback`s (`keeps[i]` rows of `ds[i]`'s window on `seqs[i]`), the lanes that replay the Del
        pub fn rollbackMany(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !void {
            if (o.main != null) return error.UnsupportedRankOperation;
            const e = o.e;
            const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
            var qs: [roll.lanes_max]*prompt.Seq = undefined;
            var wd: [roll.lanes_max]*Draft = undefined;
            var ks: [roll.lanes_max]usize = undefined;
            var rows: usize = 0;
            var n: usize = 0;
            for (seqs, ds, keeps) |seq, d, keep| {
                // a lane the batch cannot take (a whole or settled keep, a pending-row log) goes its own way
                if (d.log != null or keep == 0 or keep >= d.rows or !d.open) {
                    try o.rollback(seq, d, keep);
                    continue;
                }
                if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
                for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
                    _ = try e.batch_k.gdnSet(lw.heads);
                    if (!lw.heads.eql(seq.heads)) return error.DraftHeads;
                };
                if (n == roll.lanes_max or rows + keep > s.cap) {
                    try o.replayLanes(s, qs[0..n], wd[0..n], ks[0..n]);
                    n = 0;
                    rows = 0;
                }
                qs[n] = seq;
                wd[n] = d;
                ks[n] = keep;
                n += 1;
                rows += keep;
            }
            if (n > 0) try o.replayLanes(s, qs[0..n], wd[0..n], ks[0..n]);
        }

        /// rollback's bookkeeping for each lane, then their replays (together when the lanes kernels take them).
        fn replayLanes(o: Self, s: *parts.Scratch, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !void {
            for (seqs, ds, keeps) |seq, d, keep| {
                seq.fed = d.fed0 + keep;
                var hist = d.history;
                for (d.ids[0..keep]) |t| hist = .{ hist[1], t };
                seq.history = hist;
            }
            if (!try roll.replayMany(o.e, s, seqs, ds, keeps)) {
                for (seqs, ds, keeps) |seq, d, keep| try roll.replayEager(o.e, s, seq, d, keep);
            }
            for (ds, keeps) |d, keep| {
                d.rows = keep;
                d.open = false;
            }
        }

        /// Lends or returns the load's shared wide-window buffers on shared-wide loads (no-op when `d.own == null` and `!lone`).
        fn lendWide(o: Self, d: *Draft, lone: bool) !void {
            if (lone == (d.own != null)) return;
            const w = @import("cuda_mtp_wide.zig");
            try o.e.joinRollback(); // the last window's rollback reads the buffers it ran in
            if (lone) try w.lend(d, o.wide.?) else w.giveBack(d);
        }

        /// Whether an n-row window keeps a rollback; with a log its control word goes to the device (full: flushed).
        fn lateBefore(o: Self, seq: *prompt.Seq, d: *Draft, n: usize) !bool {
            if (d.log == null) return n > 1;
            if (d.pending + n > batch.late_rows) try o.flushLate(seq, d);
            if (n == 1 and d.pending == 0) return false;
            try o.lateCtl(d);
            return true;
        }

        /// The log's first pending row | its pending rows << 16 on the device (fn_late's ctl), in stream order.
        fn lateCtl(o: Self, d: *const Draft) !void {
            const st = o.stream();
            try st.d.check(st.d.api.cuMemsetD32Async(d.log.?.ptr, d.log_first | d.pending << 16, 1, st.handle), "cuMemsetD32Async");
        }

        /// The pending rows applied to the DeltaNet states in place: they stand at seq.fed as without a log.
        pub fn flushLate(o: Self, seq: *prompt.Seq, d: *Draft) !void {
            if (d.log == null or d.pending == 0) return;
            if (d.open) return error.CannotRewind;
            try o.e.joinRollback();
            const st = o.stream();
            try o.lateCtl(d);
            var li: usize = 0;
            for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
                if (!lw.linear) continue;
                defer li += 1;
                const lk = d.keep.layers[layer];
                var a: cuda.Args = .{};
                a.add(@as(u64, 0));
                a.add(lk.log);
                a.add(lk.log_ctl);
                a.add(cint(batch.late_rows));
                a.add(cint(batch.late_rows));
                a.add(seq.state[li].ptr);
                a.add(seq.state[li].ptr);
                a.add(cint(0));
                a.add(@as(u64, 0));
                try cuda.launch.launch(o.e.batch_k.chainLateLayer(li), .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, st, &a);
            }
            d.log_first = 0;
            d.pending = 0;
        }

        /// The window's rows drawn at their keyed positions (fed0 + 1 + r), each within its `masks` row if any.
        pub fn draws(o: Self, d: *Draft, sm: ?Sampling, masks: []const u32, out: []u32) !void {
            return draw.draws(o.h, o.stream(), o.e.gpa, d, sm, masks, out);
        }

        /// Keep the window's first `keep` rows (Python forward.commit) from its saved rows; a repeat is a no-op.
        pub fn rollback(o: Self, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
            if (d.tree_open) {
                var pbuf: [@import("cuda_tree.zig").max_rows]u32 = undefined;
                if (keep == 0 or keep > d.rows or keep > pbuf.len) return error.CannotRewind;
                for (0..keep) |i| pbuf[i] = @intCast(i);
                return o.keepTree(seq, d, pbuf[0..keep]);
            }
            if (o.main) |m| return m.rollback(m.ptr, seq, d, keep);
            if (keep == 0 or keep > d.rows) return error.CannotRewind;
            if (keep == d.rows) {
                if (comptime @hasField(@TypeOf(o.e.*), "stage_prof")) {
                    if (o.e.stage_prof) |sp| {
                        const kind: @import("dfly2_stage_prof.zig").RollbackKind = if (d.open) .settle_noop else .idempotent_noop;
                        sp.noteRollbackKind(sp.currentSlice(), kind);
                    }
                }
                return d.settle(seq);
            }
            if (!d.open) return error.CannotRewind;
            const e = o.e;
            const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
            const k = &e.batch_k;
            // refused before any change: kernels for every layer's heads, saved rows at the sequence's
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
                _ = try k.gdnSet(lw.heads);
                if (!lw.heads.eql(seq.heads)) return error.DraftHeads;
            };
            seq.fed = d.fed0 + keep;
            var hist = d.history;
            for (d.ids[0..keep]) |t| hist = .{ hist[1], t };
            seq.history = hist;
            if (d.log != null) {
                // pending rows: the kept rows stay in the log; the conv windows and n-gram tail move on in one launch
                try roll.lateRoll(o, seq, d, keep);
                d.keptLate(keep);
                d.rows = keep;
                d.open = false;
                return;
            }
            try roll.replay(e, s, seq, d, keep);
            d.rows = keep;
            d.open = false;
        }
    };
}

test {
    _ = @import("cuda_mtp_tail.zig");
}

/// One shared head loop over its operator boundary: forward work, reductions, guarded picks and stop policy.
pub fn draftMany(o: anytype, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, sms: []const ?Sampling, confidences: []const f64, outs: []const *Chain) !void {
    const h = o.h;
    const n_l = ds.len;
    for (ds, outs) |d, out| {
        out.n = 0;
        if (d.drafted > 0) {
            d.len -= d.drafted;
            d.drafted = 0;
        }
    }
    try o.forwardHeadMany(ds, nexts, rows, true);
    var act: [max_lanes]usize = undefined;
    var n_act: usize = 0;
    for (counts, 0..) |c, i| if (c > 0) {
        act[n_act] = i;
        n_act += 1;
    };
    var stops: [max_lanes]mtp.Stop = undefined;
    for (stops[0..ds.len], confidences) |*st, c| st.* = .{ .c = c };
    var j: usize = 0;
    var best_host: [max_lanes * 4]f32 = undefined;
    var step_ds: [max_lanes]*Draft = undefined;
    var step_next: [max_lanes][1]u32 = undefined;
    var step_nexts: [max_lanes][]const u32 = undefined;
    var step_rows: [max_lanes]u64 = undefined;
    while (n_act > 0 and j < max_chain) : (j += 1) {
        var ready: ?@import("cuda_draft_draw.zig").Ready = null;
        if (h.draw_batch.on and !(if (@hasField(@TypeOf(o), "main")) o.main != null else false)) {
            ready = try @import("cuda_draft_draw.zig").gather(h, o.stream(), ds, act[0..n_act], sms);
        } else {
            for (act[0..n_act], 0..) |i, r| try h.best(o.stream(), ds[i].dlogits.ptr, h.ids.len, h.ids.len, 1, ds[0].best.ptr + r * 16);
            try download(o.stream(), std.mem.sliceAsBytes(best_host[0 .. n_act * 4]), ds[0].best.ptr);
        }
        var next_act: usize = 0;
        var n_step: usize = 0;
        for (act[0..n_act], 0..) |i, r| {
            const got = if (ready) |*rd|
                try rd.pick(h, o.stream(), o.e.gpa, ds[i], r, positions[i] + j, sms[i], true)
            else
                try draw.pick(h, o.stream(), o.e.gpa, ds[i], best_host[r * 4 ..][0..4].*, positions[i] + j, sms[i], true);
            const out = outs[i];
            const t = stops[i].take(j, got.prob);
            if (!t.propose) continue;
            out.tokens[out.n] = got.token;
            out.probs[out.n] = got.prob;
            out.n += 1;
            if (!t.more) continue;
            if (j + 1 < @min(counts[i], max_chain)) {
                step_ds[n_step] = ds[i];
                step_next[n_step] = .{got.token};
                step_nexts[n_step] = &step_next[n_step];
                step_rows[n_step] = ds[i].out.ptr;
                n_step += 1;
                act[next_act] = i;
                next_act += 1;
            }
        }
        if (n_step > 0) {
            try o.forwardHeadMany(step_ds[0..n_step], step_nexts[0..n_step], step_rows[0..n_step], true);
            for (step_ds[0..n_step]) |d| d.drafted += 1;
        }
        n_act = next_act;
    }
    _ = n_l;
}
