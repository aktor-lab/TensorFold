//! The batched pass: a chunk of rows through each layer at once, each row's bits those of a one-row pass.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const marks = @import("cuda_batch_marks.zig");
const ple = @import("cuda_ple.zig");
const ple_device = @import("cuda_ple_device.zig");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const parts = @import("cuda_batch_state.zig");
const hc = @import("cuda_batch_hc.zig");
const batch_lanes = @import("cuda_batch_lanes.zig");
const tiles = @import("cuda_tiles.zig");
const tk = @import("cuda_tile_kernels.zig");
const moe_native = @import("cuda_moe_native.zig");
const zs = @import("cuda_zero_slice.zig");
const ops = @import("cuda_batch_ops.zig");
const split_lane = @import("cuda_split_lane.zig");
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const vocab = wt.vocab;
const experts_n = wt.experts_n;
const moe_w = wt.moe_w;
const tile = wt.tile;
const head_dim = wt.head_dim;
const index_heads = wt.index_heads;
const index_dim = wt.index_dim;
const half = wt.half;
const proj_n = wt.proj_n;
const nch = wt.nch;
const ple_layer = wt.ple_layer;
const ple_tail_n = wt.ple_tail_n;
const hc_sk = wt.hc_sk;
const out_sk = wt.out_sk;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const Layer = load.Layer;
/// Normed-stream partial sums a row: D / 256 blocks of each stream.
pub const pss_n = (dims / 256) * streams;
/// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
pub const att_rows = parts.att_rows;
/// Rows a pass holds at most unless asked for more.
pub const default_chunk = parts.default_chunk;
pub const max_chunk = parts.max_chunk;
const ratio = wt.index_ratio;
const top = wt.index_top;
const idw = wt.index_idw;
const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
/// Pairs an expert item takes: the core rows kernel's tile.
const rows_tile: usize = cuda.experts.RowsExperts.tile;
const plan_small: usize = cuda.grouped.small;
pub fn cint(v: usize) c_int {
    return @intCast(v);
}
pub fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}
pub const Logits = parts.Logits;
pub const HcKeep = parts.HcKeep;
pub const LayerKeep = parts.LayerKeep;
pub const Keep = parts.Keep;
pub const Span = parts.Span;
pub const MoeAdd = parts.MoeAdd;
pub const pocket_stride = parts.pocket_stride;
pub const Hooks = parts.Hooks;
pub const Mark = parts.Mark;
pub const max_marks = parts.max_marks;
pub const late_rows = parts.late_rows;
pub const lateStore = parts.lateStore;
pub const late_row_bytes = parts.late_row_bytes;
pub const Kernels = parts.Kernels;
pub const Scratch = parts.Scratch;
pub const SeqState = parts.SeqState;
pub const scoreStride = parts.scoreStride;
pub const scoreBytes = parts.scoreBytes;
pub const Lane = parts.Lane;
pub const Model = parts.Model;
const Gather = parts.Gather;
pub fn Pass(comptime Tri: type) type {
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        io: std.Io,
        stream: cuda.Stream,
        tri: Tri,
        k: *const Kernels,
        s: *Scratch,
        m: Model,
        seq: SeqState,
        hooks: Hooks,
        /// A decode round: row r is lanes[r]'s token at its own position and state; empty, the rows continue `seq`.
        lanes: []const Lane = &.{},
        rows: usize = 0,
        pos0: usize = 0,
        /// The MoE write-back the next layer (or the head) applies first, and the layer it came from.
        pending: ?usize = null,
        /// K slices the last out projection wrote to part (1 when the prompt tile folded them).
        out_slices: usize = out_sk,
        prepared: bool = false,
        /// The pending write-back's branch sits in fp32 in moe_f32 (something added to it, or it is kept).
        pending_f32: bool = false,
        /// This layer's FITQ MoE prompt scatter writes BF16 routed slots into s.y and keeps shared down BF16 in kit.ys.
        moe_y_bf16: bool = false,
        /// The pending MoE write-back sits in BF16 routed slots of s.y + optional direct shared BF16 buffer.
        pending_y_bf16: bool = false,
        wbn_tail_fed: bool = false,
        pending_shared_bf16: u64 = 0,
        pending_shared_f32: bool = false,
        /// `tp_mailbox_moe_wb` already wrote the last MoE branch into s.h and updated s.pss for all rows (skip next wri
        pss_ready: bool = false,
        /// Tell `cuda_tp2.expertSum` to fuse HC writeback into `tp_mailbox_moe_wb` for this layer.
        moe_fuse_wb: bool = false,
        /// This layer's out projection leaves part's other slices alone; its writeback adds the zero slice once.
        zero_slices: bool = false,
        /// This layer's FITQ out projection left BF16 rows in kit.ybf (no fp32 widen); restPart uses fn_hc_writeback_bf
        out_bf16: bool = false,
        /// stageWindow or prestage queued the pass's uploads (ids, positions, n-gram rows): it launches kernels alone.
        staged: bool = false,
        /// This round's lanes take their attention in one launch a kernel (batch_lanes, TF_FLASHNEXT_ATTN_LANES).
        lanes_attn: bool = false,
        /// This round's DeltaNet + PLE lane descriptors are staged in s.gdn_lanes_tab (reusable verify CUDA graphs).
        lanes_gdn_staged: bool = false,
        /// This round's >16-lane DeltaNet descriptors are staged in s.gdn_lanes_tab (c=17..64 batched *_p kernels).
        lanes_gdn_wide: bool = false,
        /// A TP1 DFlash2 verify whose outputs fit its bucket's padded rows.
        stage_tp1_verify: bool = false,
        /// Whether any lane in a staged round carries rollback keeps (decides if fn_gdn_lanes_keep_p launches).
        lanes_gdn_keep: bool = false,
        /// Bucketed grid.x row cap (8/16/32) for staged GDN front, PLE conv, and QSA lane launches.
        lanes_gdn_row_cap: u32 = 8,
        /// Two cards, a prompt chunk's half (cuda_tp2_halves.zig): its exchanges on the side stream, its event pair.
        ov: ?@import("cuda_tp2.zig").Ov = null,
        /// With `ov`: the layer whose out projection waits for its gathered input (restPart runs it).
        deferred: ?*const Layer = null,
        /// With `ov`: an expert sum in flight on the side stream; the next write-back waits for it (settle).
        side_sum: bool = false,
        /// The lanes are several streams' prompt chunks (Engine.sharedPrompt): a lane's rows may pass att_rows, its
        prompt_lanes: bool = false,
        // ---- launches ----------------------------------------------------------------------------------------
        pub fn lane(self: *Self, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
            if (try zs.lane(self.k, self.stream, self.s, self.zero_slices, x, w, part, m, sk)) |one| return one;
            return tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk);
        }
        pub fn sumSlices(self: *Self, part: u64, out: u64, bf16: bool, n: usize, sk: usize) !void {
            return ops.sumSlices(self.k, self.stream, part, out, bf16, n, sk);
        }
        pub fn shiftWindow(self: *Self, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
            return ops.shiftWindow(self.k, self.stream, win, rows_ptr, stride, n, taps, c);
        }
        /// rows x width 16-bit columns from src (src_pitch values a row) to dst (dst_pitch); dst 0: none.
        pub fn copyCols(self: *Self, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) !void {
            return ops.copyCols(self.k, self.stream, src, src_pitch, dst, dst_pitch, width, rows);
        }
        /// The adds to layer `l`'s MoE output: a training pass's, else the model's pockets; null: none there.
        pub fn addAt(self: *const Self, l: usize) ?MoeAdd {
            const m = self.hooks.moe_add orelse self.m.pocket orelse return null;
            return if (m.at(l)) m else null;
        }

        pub fn copy(self: *Self, dst: u64, src: u64, n: usize) !void {
            if (dst == 0 or n == 0) return;
            const d = self.stream.d;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, self.stream.handle), "cuMemcpyDtoDAsync");
        }

        /// A queued copy from pinned host bytes (the scratch's staging), which must stay unchanged until it lands.
        pub fn upload(self: *Self, dst: u64, bytes: []const u8) !void {
            try self.s.upload(dst, bytes);
        }

        // ---- the blocks ----------------------------------------------------------------------------------------

        /// The pending MoE output (or none: mode 0, the streams' sums alone) written back into rows [r0, r0 + n).
        pub fn writeback(self: *Self, r0: usize, n: usize) !void {
            const s = self.s;
            const dummy = s.dummy;
            const h = s.h + r0 * self.m.hidden * streams * 2;
            const pss = s.pss + r0 * (self.m.hidden / 256) * streams * 4;
            const inj = s.inj + r0 * streams * 2;
            const rs = self.rows * self.m.hidden;
            if (self.pending == null) {
                if (self.pss_ready and r0 == 0 and n == self.rows) {
                    self.pss_ready = false;
                    return;
                }
                self.pss_ready = false;
                try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", dummy, dummy, "*bf16", dummy, "*bf16", rs, n, self.m.hidden, streams, 0, 1, 1, 1);
                return;
            }
            self.pending = null;
            self.pss_ready = false;
            if (self.pending_f32) {
                // the fp32 branch rounded once, as MODE 2 rounds its sum (a slice of one)
                self.pending_f32 = false;
                try self.tri.hcWriteback(h, h, pss, s.moe_f32 + r0 * self.m.hidden * 4, "*fp32", inj, dummy, "*bf16", dummy, "*bf16", rs, n, self.m.hidden, streams, 4, 1, 1, 1);
                return;
            }
            const y = s.y + r0 * s.slots * self.m.hidden * 4;
            const wts = s.wts + r0 * s.slots * 4;
            try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", inj, y, "*fp32", wts, "*fp32", rs, n, self.m.hidden, streams, 2, s.slots - 1, s.slots, 1);
        }

        /// A read-out over rows [r0, r0 + n) of the streams: mixed and its group sums, and the inject gates.
        pub fn readout(self: *Self, hc_w: HcW, r0: usize, n: usize) !void {
            return self.readoutKeep(hc_w, r0, n, .{});
        }

        /// readout, keeping what its backward reads (rows r0 = 0 on): the streams, normed rows, v, up rows, gates.
        pub fn readoutKeep(self: *Self, hc_w: HcW, r0: usize, n: usize, keep: HcKeep) !void {
            const s = self.s;
            const h = s.h + r0 * hc_w.down.k * 2;
            const pss = s.pss + r0 * (hc_w.down.k / 256) * 4;
            const inj = s.inj + r0 * streams * 2;
            const norm = s.norm + r0 * hc_w.down.k * 2;
            const act = s.act + r0 * hc_w.up.k * 2;
            const xs_act = s.xs_act + r0 * (hc_w.up.k / 32) * 4;
            // a FITQ read-out keeps nothing for a backward: refused
            if (hc_w.down.fitq != null and !std.meta.eql(keep, HcKeep{})) return error.UnsupportedQuantization;
            if (hc_w.down.native != null or hc_w.down.fitq != null) {
                if (hc_w.down.native != null and std.meta.eql(keep, HcKeep{}) and hc.promptFused(self, hc_w, n))
                    return tiles.readoutFused(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
                const fp = @import("cuda_fitq_pass.zig");
                // a FITQ read-out at decode rows normalizes inside its launch when it can
                if (hc_w.down.fitq != null and std.meta.eql(keep, HcKeep{})) if (fp.foldedArgs(self, hc_w, r0, n, h, pss, eps)) |fa|
                    return self.tri.own.?.hcReadout(self.stream, fa.code, fa.a);
                try self.tri.hcNormalize(h, pss, hc_w.scale.ptr, norm, eps, n, hc_w.down.k / streams, streams);
                if (hc_w.down.fitq != null) return @import("cuda_fitq_pass.zig").readout(self, hc_w, r0, n);
                return hc.readoutNative(self, hc_w, r0, n);
            }
            if (n >= self.k.forms.readout_rows and self.tri.readoutTilesOwned() and std.meta.eql(keep, HcKeep{})) return tiles.readout(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
            try self.copy(keep.h, h, n * hc_w.down.k * 2);
            if (hc_sk * n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor;
            try self.tri.hcDown(h, pss, hc_w.scale.ptr, norm, hc_w.down.w.ptr, hc_w.down.s.ptr, hc_w.down.b.ptr, s.dn, s.hc_part, eps, n, hc_w.n_down, hc_w.down.k, hc_w.down.k / streams, hc_w.down.k / streams / 256, streams, hc_sk);
            if (keep.v != 0) try self.sumSlices(s.hc_part, keep.v, false, n * hc_w.n_down, hc_sk);
            const inj_ptr = if (hc_w.has_inj == 1) inj else act;
            try self.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, hc_sk, n, streams, hc_w.up.k, hc_w.n_down, hc_w.has_inj);
            const mixed = s.mixed + r0 * (hc_w.down.k / streams) * 2;
            const xsm = s.xsm + r0 * (hc_w.down.k / streams / 32) * 4;
            if (keep.up != 0) {
                try self.tri.hcUpmixUp(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, keep.up, n, hc_w.down.k, hc_w.up.k, hc_w.down.k / streams, streams);
            } else try self.tri.hcUpmix(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, n, hc_w.down.k, hc_w.up.k, hc_w.down.k / streams, streams);
            try self.copy(keep.normed, norm, n * hc_w.down.k * 2);
            if (hc_w.has_inj == 1) try self.copy(keep.inject, inj, n * streams * 2);
        }

        const batch_blocks = @import("cuda_batch_blocks.zig");
        pub fn pleBlock(self: *Self, lw: *const Layer, ids: []const u32) !void { return batch_blocks.pleBlock(self, lw, ids); }
        pub fn gdnBlock(self: *Self, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void { return @import("cuda_batch_gdn_block.zig").block(self, lw, layer, li, keep); }
        pub fn attnBlock(self: *Self, lw: *const Layer, ai: usize) !void { return batch_blocks.attnBlock(self, lw, ai); }
        pub fn attnBlockKeep(self: *Self, lw: *const Layer, ai: usize, keep: LayerKeep) !void { return batch_blocks.attnBlockKeep(self, lw, ai, keep); }
        pub fn moeBlock(self: *Self, lw: *const Layer) !void { return batch_blocks.moeBlock(self, lw); }
        pub fn moeBlockKeep(self: *Self, lw: *const Layer, keep: LayerKeep) !void { return batch_blocks.moeBlockKeep(self, lw, keep); }
        pub const RowsAt = @import("cuda_batch_cache.zig").RowsAt;
        pub fn attnBlockCache(self: *Self, lw: *const Layer, ai: usize) !void { return @import("cuda_batch_cache.zig").block(self, lw, ai); }
        pub fn attnRowsCache(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void { return @import("cuda_batch_cache.zig").rows(self, lw, ai, pa, n, at); }
        pub fn attnRows(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void { _ = try batch_blocks.attnRows(self, lw, ai, pa, n, .{ .pos = at.pos, .q = at.q, .iq = at.iq, .ao = at.ao }); }
        pub fn stage(self: *Self, ids: []const u32) !void {
            const s = self.s;
            if (!self.prepared) try s.ready();
            try self.uploadIds(ids);
            if (self.hooks.tree_parents) |parents| {
                const tree_mod = @import("cuda_tree.zig");
                const desc = try tree_mod.buildDesc(parents, self.pos0);
                const h_tree = s.hostTree();
                @memcpy(h_tree, std.mem.asBytes(&desc));
                try self.upload(s.tree_desc, h_tree);
            }
            self.lanes_attn = batch_lanes.useAttn(self, ids.len);
            if (self.lanes_attn) try batch_lanes.stageAttn(self);
            try @import("cuda_batch_gdn_lanes.zig").stageGdn(self);
            if (!self.lanes_gdn_staged) try @import("cuda_batch_gdn_lanes.zig").stageGdnWide(self);
            if (!self.prepared) try s.uploaded();
        }

        fn uploadIds(self: *Self, ids: []const u32) !void {
            const s = self.s;
            const n = ids.len;
            const id32 = s.hostIds(n);
            for (id32, ids) |*o, v| o.* = @intCast(v);
            try self.upload(s.ids, std.mem.sliceAsBytes(id32));
            // one int a block (a round: a row; a prompt lane: a block of att_rows of its rows), 16 bytes apart:
            var blocks: usize = 0;
            if (self.prompt_lanes) {
                for (self.lanes) |l| blocks += batch_lanes.slots(l.rows);
            } else blocks = if (self.lanes.len > 0) self.lanes.len else cdiv(n, att_rows);
            const pos = s.hostPos(blocks * 4);
            @memset(pos, 0);
            if (self.prompt_lanes) {
                var b: usize = 0;
                for (self.lanes) |l| for (0..batch_lanes.slots(l.rows)) |k| {
                    pos[4 * b] = @intCast(l.pos + k * att_rows);
                    b += 1;
                };
            } else for (0..blocks) |b| pos[4 * b] = @intCast(if (self.lanes.len > 0) self.lanes[b].pos else self.pos0 + b * att_rows);
            try self.upload(s.pos, std.mem.sliceAsBytes(pos));
        }

        /// A step graph's host side before each launch: ids, positions, attention table, then the chunk's n-gram inputs
        pub fn prestage(self: *Self, ids: []const u32, pos0: usize) !void {
            const s = self.s;
            const n = ids.len;
            if (n == 0 or n > s.cap) return error.UnexpectedTensor;
            self.pos0 = pos0;
            try s.ready();
            try self.uploadIds(ids);
            // the lanes' attention table: their caches, positions and rows (the launches' grids are in the key)
            self.lanes_attn = batch_lanes.useAttn(self, n);
            if (self.lanes_attn) try batch_lanes.stageAttn(self);
            self.lanes_gdn_staged = false;
            try @import("cuda_batch_gdn_lanes.zig").stageGdnWide(self);
            try self.stageNgram(ids);
            try s.uploaded();
        }

        /// The rows' n-gram inputs queued behind the ids: each row's history ids when the card builds the rows
        pub fn stageNgram(self: *Self, ids: []const u32) !void {
            const s = self.s;
            const n = ids.len;
            if (self.m.ngram_dev) |nd| {
                const hist = s.hostHist(n * nd.hn);
                if (self.lanes.len == 0) {
                    if (self.hooks.tree_parents) |parents| {
                        try @import("cuda_tree.zig").histRowsTree(self.seq.history[0..], ids, parents, hist);
                    } else {
                        try ple_device.histRows(self.seq.history[0..], ids, hist);
                    }
                }
                var row0: usize = 0;
                for (self.lanes) |l| {
                    try ple_device.histRows(l.seq.history[0..], ids[row0..][0..l.rows], hist[row0 * nd.hn ..][0 .. l.rows * nd.hn]);
                    row0 += l.rows;
                }
                if (self.lanes.len > 0 and row0 < n) @memset(hist[row0 * nd.hn .. n * nd.hn], 0);
                return self.upload(s.ple_hist, std.mem.sliceAsBytes(hist));
            }
            const emb = s.hostEmb(n);
            const xs = s.hostXs(n);
            var gather: Gather = .{ .ngram = self.m.ngram, .history = self.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = self.io, .lanes = self.lanes, .tree_parents = self.hooks.tree_parents };
            gather.main();
            if (gather.failed) |err| return err;
            try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
            try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
        }

        /// Whether this pass over `n` rows runs the lanes' one-launch attention (a step graph's key names it).
        pub fn attnLanes(self: *Self, n: usize) bool {
            return batch_lanes.useAttn(self, n);
        }

        /// One chunk of rows at positions pos0.. through every layer and the head.
        pub fn chunk(self: *Self, ids: []const u32, pos0: usize, logits_host: ?[]u8) !void {
            const s = self.s;
            const n = ids.len;
            const t0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
            // a staged chunk (a graph's) only launches: nothing to wait for or time while it is captured
            defer if (Kernels.profile() and !self.staged) {
                self.complete() catch {};
                std.debug.print("batch: {d} rows at {d} in {d:.1} ms\n", .{ n, pos0, @as(f64, @floatFromInt(std.Io.Clock.awake.now(self.io).toNanoseconds() - t0)) / 1e6 });
            };
            if (n == 0 or n > s.cap) return error.UnexpectedTensor;
            if (self.prompt_lanes) {
                // shared prompt chunks: the last rows of the lanes that end their prompts, or none; no rollback kept
                if (self.lanes.len == 0 or (self.hooks.logits != .lasts and self.hooks.logits != .none) or self.hooks.keep != null or self.hooks.streams != 0 or self.hooks.moe_add != null) return error.UnexpectedTensor;
                try batch_lanes.checkPromptLanes(self.lanes, n);
            } else if (self.lanes.len > 0) {
                // shared rounds read every row's scores; a lane keeps its own rollback and hidden rows, nothing else
                if (self.hooks.logits != .all or self.hooks.keep != null or self.hooks.streams != 0 or self.hooks.moe_add != null) return error.UnexpectedTensor;
                if (self.staged and @import("dflash.zig").overlapOptOn()) try batch_lanes.checkLanesPadded(self.lanes, n) else try batch_lanes.checkLanes(self.lanes, n);
            } else if (pos0 + n > self.seq.cap) return error.UnexpectedTensor;
            self.rows = n;
            self.pos0 = pos0;
            self.pending = null;
            self.pending_f32 = false;
            self.moe_y_bf16 = false;
            self.pending_y_bf16 = false;
            self.wbn_tail_fed = false;
            self.pending_shared_bf16 = 0;
            self.pending_shared_f32 = false;
            self.pss_ready = false;
            self.moe_fuse_wb = false;
            // the gather writes the scratch's pinned rows, so the last pass's uploads must have read them first
            if (!self.prepared and !self.staged) try s.ready();
            // the card builds the n-gram rows on its side stream beside layer 0; else a host thread gathers them
            const dev = self.m.ngram_dev;
            const emb = s.hostEmb(n);
            const xs = s.hostXs(n);
            var gather: Gather = .{ .ngram = self.m.ngram, .history = self.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = self.io, .lanes = self.lanes, .tree_parents = self.hooks.tree_parents };
            var thread: ?std.Thread = if (dev != null or self.prepared or self.staged) null else try std.Thread.spawn(.{}, Gather.main, .{&gather});
            defer if (thread) |th| th.join();
            if (!self.staged and dev != null) {
                // ids, positions and histories behind one fence, as stageWindow stages a window
                const was = self.prepared;
                self.prepared = true;
                defer self.prepared = was;
                try self.stage(ids);
                try self.stageNgram(ids);
                if (!was) try s.uploaded();
            } else if (!self.staged) try self.stage(ids);
            try self.embedRows(n);
            if (dev) |nd| try nd.fork(self.k.ngram_rows, self.stream, s.ids, s.ple_hist, n, s.ple_emb, s.ple_xs);
            try @import("cuda_media.zig").inject(self.seq.media, self.lanes, self.stream, s.h, self.pos0, n);
            for (self.m.layers, 0..) |*lw, layer| {
                const keep: LayerKeep = if (self.hooks.keep) |kp| kp.layers[layer] else .{};
                if (layer == ple_layer) {
                    if (dev) |nd| try nd.join(self.stream) else {
                        if (thread) |th| th.join();
                        thread = null;
                        if (gather.failed) |err| return err;
                        // a staged chunk's n-gram rows are on the device already (stageWindow, prestage)
                        if (!self.staged) {
                            if (Kernels.profile()) std.debug.print("batch: {d} rows' n-gram rows gathered on the host in {d:.1} ms\n", .{ n, @as(f64, @floatFromInt(gather.ns)) / 1e6 });
                            try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
                            try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
                            if (!self.prepared) try s.uploaded();
                        }
                    }
                    if (self.pending != null) try self.writeback(0, n);
                    try self.pleBlock(lw, ids);
                }
                try self.decoderLayer(lw, layer, keep);
            }
            try self.head(logits_host);
        }

        /// The staged ids' embedding rows into every stream of h.
        pub fn embedRows(self: *Self, n: usize) !void {
            try self.tri.embedRows(self.m.table, self.s.ids, self.s.h, self.m.hidden, streams, n);
        }

        /// Decoder layer `layer` over the pass's rows after its n-gram block: its MoE output left pending.
        pub fn decoderLayer(self: *Self, lw: *const Layer, layer: usize, keep: LayerKeep) !void {
            try self.mixerPart(lw, layer, keep);
            try self.restPart(lw, layer, keep);
        }

        /// decoderLayer to its mixer's output (with `ov`: the out projection's input gathering on the side stream).
        pub fn mixerPart(self: *Self, lw: *const Layer, layer: usize, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            try @import("cuda_tp2.zig").settle(self);
            if (hc.fuses(self, lw.attn_hc, n, keep.attn_hc)) {
                try hc.writebackNorm(self, lw.attn_hc, 0, n);
                try hc.readoutNative(self, lw.attn_hc, 0, n);
            } else if (hc.bf16FastEligible(self, lw.attn_hc, 0, n, keep.attn_hc) and (self.pending != null or !self.pss_ready)) {
                const pending_f32 = self.pending_f32;
                const had_pending = self.pending != null;
                self.pending = null;
                self.pending_f32 = false;
                self.pss_ready = false;
                if (had_pending and pending_f32) {
                    try hc.writebackNormBf16Fast(self, lw.attn_hc, n, s.moe_f32, s.inj, s.dummy, s.dummy, n * self.m.hidden, 2, 1);
                } else if (had_pending) {
                    try hc.writebackNormBf16Fast(self, lw.attn_hc, n, s.dummy, s.inj, s.y, s.wts, n * self.m.hidden, 4, 1);
                } else {
                    try hc.writebackNormBf16Fast(self, lw.attn_hc, n, s.dummy, s.dummy, s.dummy, s.dummy, n * self.m.hidden, 3, 1);
                }
                try hc.readoutBf16Fast(self, lw.attn_hc, n);
            } else {
                const fp = @import("cuda_fitq_pass.zig");
                const wb_fa = if (lw.attn_hc.down.fitq != null and std.meta.eql(keep.attn_hc, parts.HcKeep{})) blk: {
                    if (self.pending != null and self.pending_f32)
                        break :blk fp.foldedWbArgs(self, lw.attn_hc, 0, n, s.h, s.pss, eps, s.moe_f32, s.inj, 2);
                    if (self.pending != null and !self.pending_f32)
                        break :blk fp.foldedWbMoeArgs(self, lw.attn_hc, 0, n, s.h, s.pss, eps, s.y, s.inj, s.wts, s.slots - 1, s.slots);
                    if (self.pending == null and !self.pss_ready)
                        break :blk fp.foldedWbArgs(self, lw.attn_hc, 0, n, s.h, s.pss, eps, 0, 0, 3);
                    break :blk null;
                } else null;
                if (wb_fa) |fa| {
                    self.pending = null;
                    self.pending_f32 = false;
                    self.pss_ready = false;
                    try self.tri.own.?.hcReadout(self.stream, fa.code, fa.a);
                } else {
                    try self.writeback(0, n);
                    try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
                }
            }
            // the layer before, written back and mixed into layer's HC readout: DFlash2's tap of it
            if (self.hooks.taps) |t| if (layer > 0) try t.at(self.stream, layer - 1, s.h, s.mixed, n);
            self.zero_slices = zs.usable(self.s.part_zero, keep.mix_branch, self.m.collective != null, lw.out.native != null);
            const mlp_fuses = hc.fuses(self, lw.mlp_hc, n, keep.mlp_hc);
            const glue_feed = @import("cuda_glue_feed.zig");
            const fuse_bf16 = mlp_fuses and (n >= glue_feed.rows_from or (lw.mlp_hc.down.native != null and lw.mlp_hc.down.k == glue_feed.feed_down_w8192.d and n >= 64)) and glue_feed.rowsOn() and cuda.fitq.moe.selfplanOn();
            self.out_bf16 = (self.ov == null or cuda.fitq.moe.selfplanOn()) and keep.mix_branch == 0 and (!mlp_fuses or fuse_bf16) and
                self.tri.writebackOwned() and self.k.fitq != null and lw.out.fitq != null and lw.out.fitq.?.tail == null;
            if (lw.linear) {
                try self.gdnBlock(lw, layer, wt.linearIndex(layer), keep);
            } else {
                try self.attnBlockKeep(lw, wt.attnIndex(layer), keep);
            }
        }

        /// decoderLayer from its mixer's out projection on (a deferred one runs here): the MoE block, left pending.
        pub fn restPart(self: *Self, lw: *const Layer, layer: usize, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const out_bf16 = self.out_bf16;
            self.out_bf16 = false;
            if (self.deferred) |dl| {
                self.deferred = null;
                self.out_slices = try @import("cuda_tp2.zig").finishOut(self, dl);
            }
            if (keep.mix_branch != 0) try self.sumSlices(s.part, keep.mix_branch, true, n * self.m.hidden, self.out_slices);
            const sl = zs.slices(self.zero_slices, s.cap, n, self.out_slices);
            self.zero_slices = false;
            if (layer + 1 == self.m.layers.len and self.unreadTail()) return; // head(.none) reads none of these rows
            if (hc.fuses(self, lw.mlp_hc, n, keep.mlp_hc)) {
                if (out_bf16) {
                    try hc.writebackNormBf16(self, lw.mlp_hc, n, self.k.fitq.?.ybf);
                } else {
                    try hc.writebackNormSlices(self, lw.mlp_hc, n, sl.stride, sl.count);
                }
                try hc.readoutNative(self, lw.mlp_hc, 0, n);
            } else if (hc.bf16FastEligible(self, lw.mlp_hc, 0, n, keep.mlp_hc)) {
                if (out_bf16) {
                    try hc.writebackNormBf16Fast(self, lw.mlp_hc, n, self.k.fitq.?.ybf, s.inj, s.dummy, s.dummy, 0, 1, 1);
                } else {
                    try hc.writebackNormBf16Fast(self, lw.mlp_hc, n, s.part, s.inj, s.dummy, s.dummy, sl.stride, 2, sl.count);
                }
                try hc.readoutBf16Fast(self, lw.mlp_hc, n);
            } else if (out_bf16) {
                const fp = @import("cuda_fitq_pass.zig");
                const wb_fa = if (lw.mlp_hc.down.fitq != null and std.meta.eql(keep.mlp_hc, parts.HcKeep{}))
                    fp.foldedWbArgs(self, lw.mlp_hc, 0, n, s.h, s.pss, eps, self.k.fitq.?.ybf, s.inj, 1)
                else
                    null;
                if (wb_fa) |fa| {
                    try self.tri.own.?.hcReadout(self.stream, fa.code, fa.a);
                } else {
                    try self.tri.hcWriteback(s.h, s.h, s.pss, self.k.fitq.?.ybf, "*bf16", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", 0, n, self.m.hidden, streams, 5, 1, 1, 1);
                    try self.readoutKeep(lw.mlp_hc, 0, n, keep.mlp_hc);
                }
            } else {
                try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", sl.stride, n, self.m.hidden, streams, 4, 1, 1, sl.count);
                try self.readoutKeep(lw.mlp_hc, 0, n, keep.mlp_hc);
            }
            // Fuse HC writeback into tp_mailbox_moe_wb only at small M <= 4 (5-20 CTAs, 0-1 loops): at M >= 8,
            self.moe_fuse_wb = self.m.tp2 != null and self.ov == null and n <= 4 and
                keep.moe_branch == 0 and self.addAt(layer) == null and self.tri.writebackOwned() and
                (layer + 1 < self.m.layers.len or self.hooks.logits == .all or self.hooks.logits == .none);
            const glue_feed_m = @import("cuda_glue_feed.zig");
            const can_y_bf16: bool = blk: {
                if (layer + 1 >= self.m.layers.len or layer + 1 == ple_layer) break :blk false;
                if (self.m.collective != null or self.m.tp2 != null or self.hooks.keep != null) break :blk false;
                if (self.addAt(layer) != null or keep.moe_branch != 0 or self.m.hidden != 2048) break :blk false;
                if (self.tri.own == null or !glue_feed_m.rowsOn() or self.k.fitq == null) break :blk false;
                const native = if (lw.native_experts) |*ne| ne else break :blk false;
                if (native.world != 1 or native.experts.format != .fitq) break :blk false;
                const fq = if (native.fitq) |*f| f else break :blk false;
                if (!cuda.fitq.moe.supportsYBf16(fq.owned.layer, n, s.slots, fq.kit.fq.smem_optin)) break :blk false;
                const sh_ok = native.shared[2].n == 2048 and (native.shared[2].fitq != null or native.shared[2].native != null);
                if (!sh_ok) break :blk false;
                const next_hc = self.m.layers[layer + 1].attn_hc;
                if (!hc.fuses(self, next_hc, n, parts.HcKeep{})) break :blk false;
                if (next_hc.down.k != glue_feed_m.feed_down_w8192.d) break :blk false;
                break :blk n >= glue_feed_m.rows_from or (next_hc.down.native != null and n >= 64);
            };
            self.moe_y_bf16 = can_y_bf16;
            try self.moeBlockKeep(lw, keep);
            self.moe_y_bf16 = false;
            self.moe_fuse_wb = false;
            try self.moeAdds(layer, keep);
            if (!self.pss_ready and can_y_bf16) {
                const kit = self.k.fitq.?;
                const sh_is_fitq = lw.native_experts.?.shared[2].fitq != null;
                self.pending_y_bf16 = true;
                self.pending_shared_f32 = !sh_is_fitq;
                self.pending_shared_bf16 = if (sh_is_fitq) (if (kit.ys != 0) kit.ys else kit.ybf) else s.shared_out;
            }
            self.pending = if (self.pss_ready) null else layer;
        }

        /// A non-final prompt chunk on one rank that nothing taps: its last layer's MLP stream and experts go unread.
        fn unreadTail(self: *const Self) bool {
            const h = self.hooks;
            return self.m.collective == null and h.logits == .none and h.streams == 0 and h.keep == null and h.moe_add == null;
        }

        pub fn complete(self: *Self) !void {
            if (self.m.collective) |c| return c.finish(self.stream);
            try self.stream.synchronize();
            if (self.m.tp2) |t| try t.check();
        }

        /// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
        pub fn projectHead(self: *Self, out: u64, n: usize) !void {
            return @import("cuda_batch_head.zig").projectHead(self, out, n);
        }

        /// A FITQ head's rows of this card's vocabulary alone into `dst` [n][headCols()] bf16 (two cards: ids from
        pub fn projectHeadLocal(self: *Self, dst: u64, n: usize) !void {
            if (self.m.head.fitq == null or n > self.s.cap) return error.UnexpectedTensor;
            return @import("cuda_fitq_pass.zig").headLocal(self, self.m.head, dst, n);
        }

        /// The vocabulary columns projectHeadLocal writes a row (vocab / 2 on two cards).
        pub fn headCols(self: *const Self) usize {
            return self.m.head.n;
        }

        /// After a layer's experts, when something adds to or keeps its output: the slots' fp32 sum, adds, kept branch.
        pub fn moeAdds(self: *Self, layer: usize, keep: LayerKeep) !void {
            return @import("cuda_batch_moe.zig").moeAdds(self, layer, keep);
        }

        pub fn head(self: *Self, logits_host: ?[]u8) !void {
            try @import("cuda_tp2.zig").settle(self);
            return @import("cuda_batch_head.zig").head(self, logits_host);
        }

        /// Host-side staging for a TP2 prompt half (ids, positions, n-gram inputs): runs outside any CUDA graph.
        pub fn halfStage(self: *Self, ids: []const u32, pos0: usize) !void {
            const s = self.s;
            const n = ids.len;
            if (n == 0 or n > s.cap or self.lanes.len > 0 or self.staged or self.seq.media != null or pos0 + n > self.seq.cap) return error.UnexpectedTensor;
            self.rows = n;
            self.pos0 = pos0;
            if (!self.prepared) try s.ready();
            const was = self.prepared;
            self.prepared = true;
            defer self.prepared = was;
            try self.stage(ids);
            try self.stageNgram(ids);
            if (!was) try s.uploaded();
        }

        pub fn halfLaunch(self: *Self) !void {
            const s = self.s;
            self.pending = null;
            self.pending_f32 = false;
            self.moe_y_bf16 = false;
            self.pending_y_bf16 = false;
            self.wbn_tail_fed = false;
            self.pending_shared_bf16 = 0;
            self.pending_shared_f32 = false;
            self.pss_ready = false;
            self.moe_fuse_wb = false;
            self.deferred = null;
            self.side_sum = false;
            self.out_bf16 = false;
            self.zero_slices = false;
            try self.embedRows(self.rows);
            if (self.m.ngram_dev) |nd| try nd.fork(self.k.ngram_rows, self.stream, s.ids, s.ple_hist, self.rows, s.ple_emb, s.ple_xs);
        }
        pub fn halfStart(self: *Self, ids: []const u32, pos0: usize) !void {
            try self.halfStage(ids, pos0);
            try self.halfLaunch();
        }
        pub fn halfPle(self: *Self, lw: *const Layer, ids: []const u32) !void {
            if (self.m.ngram_dev) |nd| try nd.join(self.stream);
            try @import("cuda_tp2.zig").settle(self);
            if (self.pending != null) try self.writeback(0, self.rows);
            try self.pleBlock(lw, ids);
        }
    };
}

test {
    _ = @import("cuda_paging_batch_test.zig");
}
