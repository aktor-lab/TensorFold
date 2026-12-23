//! Flash-Next batch pass PLE, DeltaNet, attention and MoE block drivers.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const split_lane = @import("cuda_split_lane.zig");
const moe_native = @import("cuda_moe_native.zig");
const moe_exchange = @import("cuda_moe_exchange.zig");
const batch_moe = @import("cuda_batch_moe.zig");
const batch_lanes = @import("cuda_batch_lanes.zig");
const ple = @import("cuda_ple.zig");
const attn = @import("cuda_attn.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;
const LayerKeep = parts.LayerKeep;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const experts_n = wt.experts_n;
const moe_w = wt.moe_w;
const head_dim = wt.head_dim;
const index_heads = wt.index_heads;
const index_dim = wt.index_dim;
const ratio = wt.index_ratio;
const top = wt.index_top;
const idw = wt.index_idw;
const eps = wt.eps;
const cint = @import("cuda_batch.zig").cint;
const cdiv = @import("cuda_batch.zig").cdiv;
const ple_tail_n = wt.ple_tail_n;
const att_rows = parts.att_rows;
const marks = @import("cuda_batch_marks.zig");
const scoreStride = parts.scoreStride;
const tk = @import("cuda_tile_kernels.zig");
const tiles = @import("cuda_tiles.zig");
const rows_tile: usize = cuda.experts.RowsExperts.tile;

pub fn pleBlock(self: anytype, lw: *const Layer, ids: []const u32) !void {
    const s = self.s;
    const n = self.rows;
    // the rows' n-gram embeddings (host gathers from the mapped table) are already uploaded by `stage`
    _ = ids;
    // FITQ: key and value in one planned call (one producer); otherwise a lane each
    const vsk = if (lw.key.fitq != null) try @import("cuda_fitq_pass.zig").ple(self, lw.key, lw.val, n) else blk: {
        _ = try self.lane(s.ple_emb, s.ple_xs, lw.key, s.ple_keys, s.dummy, n, 1);
        break :blk try self.lane(s.ple_emb, s.ple_xs, lw.val, s.dummy, s.ple_part, n, 4);
    };
    if (vsk > 0) try self.sumSlices(s.ple_part, s.ple_vals, true, n * lw.val.n, vsk);
    try self.tri.pleGate(s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, lw.val.n, streams);
    // pleConv modifies s.h without updating s.pss, so the next layer's writeback must recompute s.pss.
    self.pss_ready = false;
    if (self.lanes.len == 0) {
        if (self.hooks.tree_parents != null) {
            if (comptime @hasField(@TypeOf(self.tri), "own")) {
                const g = self.tri.own orelse return error.NativeGlueRequired;
                try g.pleConvTree(self.stream, s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, lw.val.n, streams, 4, 3, s.tree_desc);
                return;
            }
            return error.NativeGlueRequired;
        }
        try self.tri.pleConv(s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, lw.val.n, streams, 4, 3);
        try marks.tails(self);
        try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, lw.key.n, n, ple_tail_n, lw.key.n);
        return;
    }
    if (self.lanes_gdn_staged or self.lanes_gdn_wide) {
        const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
        const ple_tab: u64 = s.gdn_lanes_tab + gdn_lanes.ple_off;
        const nl: u32 = if (self.lanes_gdn_staged and @import("cuda_window_graph.zig").sharedFlexOn()) batch_lanes.bucketLanes(self.lanes.len) else @intCast(self.lanes.len);
        var row_cap: u32 = self.lanes_gdn_row_cap;
        if (!self.lanes_gdn_staged) {
            row_cap = 1;
            for (self.lanes) |l| row_cap = @max(row_cap, @as(u32, @intCast(l.rows)));
        }
        var ac: cuda.Args = .{};
        inline for (.{ s.ple_gated, s.ple_pss, lw.nc.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow }) |v| ac.add(v);
        ac.add(eps);
        inline for (.{ lw.val.n, streams, 4, 3 }) |v| ac.add(cint(v));
        ac.add(ple_tab);
        try cuda.launch.launch(self.k.ple_conv_lanes, .{ .grid = .{ .x = row_cap, .y = @intCast(cdiv(lw.key.n, 512)), .z = nl }, .block = .{ .x = 512 } }, self.stream, &ac);
        var as: cuda.Args = .{};
        as.add(s.ple_nrow);
        as.add(cint(lw.key.n));
        as.add(cint(ple_tail_n));
        as.add(ple_tab);
        try cuda.launch.launch(self.k.ple_shift_lanes, .{ .grid = .{ .x = @intCast(cdiv(lw.key.n, 256)), .y = nl }, .block = .{ .x = 256 } }, self.stream, &as);
        return;
    }
    // shared rounds: each lane's rows convolved over its own stream's tail, the launch its lone pass makes
    const fuse_ple = @import("cuda_batch_gdn_lanes.zig").rollbackStageOn();
    var row0: usize = 0;
    for (self.lanes) |l| {
        const g = row0 * lw.key.n * 2;
        if (fuse_ple) if (l.keep) |kp| if (kp.ple_tail != 0) try self.copy(kp.ple_tail, l.seq.tail.ptr, ple_tail_n * lw.key.n * 2);
        try self.tri.pleConv(s.ple_gated + g, s.ple_pss + row0 * streams * 4, lw.nc.ptr, l.seq.tail.ptr, lw.ple_cw.ptr, s.h + g, s.h + g, s.ple_nrow + g, eps, l.rows, lw.val.n, streams, 4, 3);
        if (fuse_ple) if (l.keep) |kp| if (kp.ple_nrow != 0) try self.copy(kp.ple_nrow, s.ple_nrow + g, l.rows * lw.key.n * 2);
        try self.shiftWindow(l.seq.tail.ptr, s.ple_nrow + g, lw.key.n, l.rows, ple_tail_n, lw.key.n);
        row0 += l.rows;
    }
}

pub fn gdnBlock(self: anytype, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void {
    return @import("cuda_batch_gdn_block.zig").block(self, lw, layer, li, keep);
}

pub fn attnBlock(self: anytype, lw: *const Layer, ai: usize) !void {
    return attnBlockKeep(self, lw, ai, .{});
}

/// attnBlock, keeping its q|gate, k and v projections and o_proj's input.
pub fn attnBlockKeep(self: anytype, lw: *const Layer, ai: usize, keep: LayerKeep) !void {
    const s = self.s;
    const n = self.rows;
    const pa = s.proj;
    const h = lw.heads;
    const pn = h.projN();
    _ = try self.lane(s.mixed, s.xsm, lw.proj, pa, s.dummy, n, 1);
    const qw2 = h.q * 2 * head_dim;
    const kw = h.kv * head_dim;
    try self.copyCols(pa, pn, keep.pq, qw2, qw2, n);
    try self.copyCols(pa + qw2 * 2, pn, keep.pk, kw, kw, n);
    try self.copyCols(pa + (qw2 + kw) * 2, pn, keep.pv, kw, kw, n);
    // merge and the output gate in one launch where our glue owns both (attnRows / lanes say whether they did)
    const gated = if (keep.gated != 0) keep.gated else s.gated;
    const xr = h.q * head_dim / 32 * 4; // a row's gate sums
    var gate_done = true;
    if (self.lanes_attn) {
        gate_done = try batch_lanes.attn(self, lw, ai, pa, gated, s.gxs_attn);
    } else if (self.lanes.len > 0) {
        // shared rounds: each lane's rope, cache writes, selection and attention on its own stream's caches
        const own_seq = self.seq;
        const own_pos0 = self.pos0;
        defer {
            self.seq = own_seq;
            self.pos0 = own_pos0;
        }
        var row0: usize = 0;
        var slot: usize = 0; // the lane's first position slot (a prompt lane takes one a block of its rows)
        for (self.lanes, 0..) |l, i| {
            self.seq = l.seq;
            self.pos0 = l.pos;
            const qo = row0 * h.q * head_dim * 2;
            const at_slot = if (self.prompt_lanes) slot else i;
            slot += batch_lanes.slots(l.rows);
            const done = try attnRows(self, lw, ai, pa + row0 * pn * 2, l.rows, .{ .pos = s.pos + at_slot * 16, .q = s.q + qo, .iq = s.iq + row0 * index_heads * index_dim * 2, .ao = s.ao + qo, .gated = gated + qo, .xs = s.gxs_attn + row0 * xr });
            gate_done = gate_done and done;
            row0 += l.rows;
        }
    } else gate_done = try attnRows(self, lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao, .gated = gated, .xs = s.gxs_attn });
    if (!gate_done) try self.tri.attnGate(s.ao, pa, gated, s.gxs_attn, n, pn, h.q, head_dim);
    self.out_slices = try split_lane.out(self, gated, s.gxs_attn, lw);
}

/// Where attnRows reads its rows' positions (16 bytes apart) and writes queries, indexer queries and outputs;
const RowsAt = struct { pos: u64, q: u64, iq: u64, ao: u64, gated: u64 = 0, xs: u64 = 0 };

/// `n` rows of self.seq from self.pos0: rope, cache writes and pooling, then scores, selection and attention;
pub fn attnRows(self: anytype, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !bool {
    const s = self.s;
    const h = lw.heads;
    const qr = h.q * head_dim * 2; // a row's queries, and its attention output
    const kc = self.seq.kc[ai].ptr;
    const vc = self.seq.vc[ai].ptr;
    const ikc = self.seq.ikc[ai].ptr;
    const pooled = self.seq.pooled[ai].ptr;
    const pg = self.seq.pg;
    if (self.hooks.tree_parents != null) {
        if (self.seq.media != null or pg.pt != 0) return error.TreesNotBuilt;
        if (comptime !@hasField(@TypeOf(self.tri), "own")) return error.NativeGlueRequired;
        const g = self.tri.own orelse return error.NativeGlueRequired;
        try g.attnPrepTree(self.stream, pa, s.tree_desc, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, at.q, kc, vc, at.iq, ikc, eps, n, h);
        const nb = scoreStride(self.seq.cap);
        const ends = self.pos0 + n;
        if (ends > self.seq.cap) return error.UnexpectedTensor;
        const score_blocks = @min(nb, cdiv(ends, ratio));
        if (ends / ratio > top) {
            try g.qsaScoresTree(self.stream, at.iq, pooled, ikc, lw.ik_scale.ptr, s.inv, s.tree_desc, self.seq.scores, eps, nb, n, score_blocks);
        }
        var a: cuda.Args = .{};
        a.add(self.seq.scores);
        a.add(s.tree_desc);
        a.add(s.qids);
        a.add(s.qnk);
        a.add(s.qspr);
        a.add(cint(nb));
        a.add(cint(idw));
        a.add(cint(top));
        a.add(cint(ratio));
        try cuda.launch.launch(self.k.select_tree, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 }, .shared = 45056 }, self.stream, &a);
        const chunks = cdiv(@min(ends, wt.dense_keys), 512);
        try self.tri.attnChunks(at.q, kc, vc, at.pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, n, h, chunks, true, pg);
        const gate_g = if (at.gated != 0) self.tri.mergeGateGlue() else null;
        const pn = h.projN();
        if (gate_g) |mg| {
            try mg.attnMergeGate(self.stream, s.po, s.pm, s.pl, at.pos, at.ao, s.qnk, s.qspr, n, h, true, pa, at.gated, at.xs, pn);
            return true;
        }
        try self.tri.attnMerge(s.po, s.pm, s.pl, at.pos, at.ao, s.qnk, s.qspr, n, h, true);
        return false;
    }
    if (self.seq.media) |m| try m.attn(self.stream, pa, at.pos, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, at.q, kc, vc, at.iq, ikc, eps, n, h, pg) else try self.tri.attnPrep(pa, at.pos, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, at.q, kc, vc, at.iq, ikc, s.dummy, s.dummy, eps, n, 0, h, pg);
    // attention.qsa_pool for the blocks these rows complete, then each block of rows' scores and attention
    if (self.seq.media) |m| try m.pooled(self.stream, ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg) else try self.tri.qsaPool(ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg);
    const nb = scoreStride(self.seq.cap);
    // prompt rows: selections for up to fused_rows rows, then one fused launch (chunks merged in the program)
    const fused = n > att_rows and self.tri.fusedAttentionOwned();
    const group: usize = if (fused) parts.fused_rows else att_rows;
    const gate_g = if (at.gated != 0 and !fused) self.tri.mergeGateGlue() else null;
    const pn = h.projN();
    var g0: usize = 0;
    while (g0 < n) : (g0 += group) {
        const gm = @min(group, n - g0);
        var r0 = g0;
        while (r0 < g0 + gm) : (r0 += att_rows) {
            const m = @min(att_rows, g0 + gm - r0);
            const ends = self.pos0 + r0 + m;
            if (ends > self.seq.cap) return error.UnexpectedTensor;
            const pos = at.pos + (r0 / att_rows) * 16;
            const iq = at.iq + r0 * index_heads * index_dim * 2;
            const sel = r0 - g0; // this block's rows in the selection buffers
            // rows past `top` complete blocks score theirs; _scores leaves the rest, so skip it when none is
            const score_blocks = if (self.hooks.sparse_pos_inv) nb else @min(nb, cdiv(ends, ratio));
            if (ends / ratio > top) {
                if (self.hooks.prompt and @hasDecl(@TypeOf(self.tri), "qsaScoresPrompt")) {
                    try self.tri.qsaScoresPrompt(iq, pooled, pos, self.seq.scores, nb, m, score_blocks, pg);
                } else {
                    try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, score_blocks, pg);
                }
            }
            var a: cuda.Args = .{};
            a.add(self.seq.scores);
            a.add(pos);
            a.add(s.qids + sel * idw * 4);
            a.add(s.qnk + sel * 4);
            a.add(s.qspr + sel * 4);
            a.add(cint(nb));
            a.add(cint(idw));
            a.add(cint(top));
            a.add(cint(ratio));
            if (top <= 1024) {
                try cuda.launch.launch(self.k.select_fast, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 }, .shared = 45056 }, self.stream, &a);
            } else {
                try cuda.launch.launch(self.k.select, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, self.stream, &a);
            }
            if (!fused) {
                const chunks = cdiv(@min(ends, wt.dense_keys), 512);
                try self.tri.attnChunks(at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, chunks, true, pg);
                if (gate_g) |g| {
                    try g.attnMergeGate(self.stream, s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, true, pa + r0 * pn * 2, at.gated + r0 * qr, at.xs + r0 * (h.q * head_dim / 32 * 4), pn);
                } else try self.tri.attnMerge(s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, true);
            }
        }
        if (fused) {
            // the group's dense rows (keys 0 .. pos: no QSA selection) in whole att_rows blocks two a block, the rest
            const dense = if (self.tri.rows2Usable(pg)) @min(gm, wt.dense_keys -| (self.pos0 + g0)) / att_rows * att_rows else 0;
            if (dense > 0) try self.tri.attnFused2(at.q + g0 * qr, kc, vc, at.pos + (g0 / att_rows) * 16, at.ao + g0 * qr, s.qids, s.qnk, s.qspr, dense, h);
            const r1 = g0 + dense;
            if (dense < gm) try self.tri.attnFused(at.q + r1 * qr, kc, vc, at.pos + (r1 / att_rows) * 16, at.ao + r1 * qr, s.qids + dense * idw * 4, s.qnk + dense * 4, s.qspr + dense * 4, gm - dense, h, pg);
        }
    }
    return gate_g != null;
}

/// Router, each row's ten experts and the shared one, the grouped expert launches: y [rows, 11, dims] fp32.
pub fn moeBlock(self: anytype, lw: *const Layer) !void {
    return moeBlockKeep(self, lw, .{});
}

/// moeBlock, keeping its input, experts and weights.
pub fn moeBlockKeep(self: anytype, lw: *const Layer, keep: LayerKeep) !void {
    const s = self.s;
    const n = self.rows;
    const pairs = n * s.slots;
    try self.copy(keep.moe_x, s.mixed, n * s.hidden * 2);
    const plan: cuda.grouped.Plan = .{ .members = s.members, .items = s.items, .counts = s.counts, .rank = s.rank, .hist = s.hist };
    // a FITQ layer's token rows on the side stream beside the router and top-k (they read the input alone)
    const early = if (lw.native_experts) |*native| try moe_native.produceEarly(self, native, n, plan) else null;
    var ep_ready = false;
    const fuse_glue = if (@import("cuda_glue.zig").Glue.routeFuseOn() and cuda.route_rows.canFuse(n, dims, experts_n, s.slots - 1) and s.router_arrive != 0)
        self.tri.routeFuseGlue()
    else
        null;
    if (lw.heads.eql(.qwen4_moe)) {
        const glue = self.tri.own orelse return error.NativeGlueRequired;
        const experts = lw.native_experts.?.experts.count;
        const hidden = lw.native_experts.?.experts.dims;
        if (@import("cuda_glue.zig").Glue.routeFuseOn() and cuda.route_rows.canFuse(n, hidden, experts, s.slots - 1) and s.router_arrive != 0) {
            const owned = &lw.native_experts.?.experts;
            if (lw.native_experts.?.world != 1) {
                try glue.route.fusedDecode(self.stream, s.mixed, hidden, lw.router.ptr, s.router_l, n, hidden, experts + 1, experts, s.slots - 1, s.picks, s.wts, s.slots, true, s.picks_ep, owned.first, owned.stride, owned.count, s.router_arrive);
                ep_ready = true;
            } else {
                try glue.route.fusedDecode(self.stream, s.mixed, hidden, lw.router.ptr, s.router_l, n, hidden, experts + 1, experts, s.slots - 1, s.picks, s.wts, s.slots, true, 0, 0, 1, 0, s.router_arrive);
            }
        } else {
            try glue.route.logits(self.stream, s.mixed, hidden, lw.router.ptr, s.router_l, n, hidden, experts + 1);
            try glue.route.topk(self.stream, s.router_l, experts + 1, experts, s.slots - 1, s.picks, s.wts, s.slots, n, true);
        }
    } else if (fuse_glue) |g| {
        const ep = if (lw.native_experts) |*native| if (native.world != 1) &native.experts else null else null;
        if (ep) |owned| {
            try g.routeFused(self.stream, s.mixed, dims, lw.router.ptr, s.router_l, s.picks, s.wts, s.picks_ep, owned.first, owned.stride, owned.count, s.router_arrive, n);
            ep_ready = true;
        } else {
            try g.routeFused(self.stream, s.mixed, dims, lw.router.ptr, s.router_l, s.picks, s.wts, 0, 0, 1, 0, s.router_arrive, n);
        }
    } else {
        try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);
        const ep = if (lw.native_experts) |*native| if (native.world != 1) &native.experts else null else null;
        if (ep != null and @import("cuda_glue.zig").Glue.topkEpFuseOn()) {
            if (self.tri.routeFuseGlue()) |g| {
                const owned = ep.?;
                try g.topkManyEp(self.stream, s.router_l, s.picks, s.wts, s.picks_ep, owned.first, owned.stride, owned.count, n);
                ep_ready = true;
            } else try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
        } else {
            try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
        }
    }
    try self.copy(keep.moe_ids, s.picks, pairs * 4);
    try self.copy(keep.moe_wts, s.wts, pairs * 4);
    if (early) |x| try self.stream.wait(x.join);
    const e = experts_n + 1;
    if (lw.native_experts) |*native| return moe_native.run(self, native, n, pairs, plan, early != null, ep_ready);
    if (n >= 64) {
        // prompt rows on 64-pair factored tiles, expert_rows' bits
        try self.k.router.route(self.stream, s.picks, pairs, e, tk.fexp_tile, plan);
        const items64 = cdiv(pairs, tk.fexp_tile) + e;
        try tiles.experts(self.stream, self.k.tiles.fexp_up, 2, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items64);
        try tiles.experts(self.stream, self.k.tiles.fexp_down, 4, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items64);
        return;
    }
    try self.k.router.route(self.stream, s.picks, pairs, e, rows_tile, plan);
    const items = cdiv(pairs, rows_tile) + e;
    try self.k.moe.run(self.stream, true, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items);
    try self.k.moe.run(self.stream, false, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items);
}

// ---- the pass ------------------------------------------------------------------------------------------
