//! A batched pass's DeltaNet block (cuda_batch.Pass.gdnBlock): projection, conv, recurrence and gated norm.
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const gdn_fused = @import("cuda_gdn_fused.zig");
const marks = @import("cuda_batch_marks.zig");
const load = @import("cuda_prompt_load.zig");
const parts = @import("cuda_batch_state.zig");
const late = @import("cuda_batch_late.zig");
const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
const split_lane = @import("cuda_split_lane.zig");
const Gdn = @import("cuda_batch_kernels.zig").Gdn;
const Heads = @import("cuda_heads.zig").Heads;
const Layer = load.Layer;
const LayerKeep = parts.LayerKeep;
const cint = @import("cuda_batch.zig").cint;
const cdiv = @import("cuda_batch.zig").cdiv;
const glue_fns = @import("cuda_glue_fns.zig");
const wt = @import("cuda_prompt_wt.zig");

pub fn block(self: anytype, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void {
    const s = self.s;
    const n = self.rows;
    const h = lw.heads;
    const g = try self.k.gdnSetLayer(h, li); // before any launch: the full kernels, or the _h8 twins for a rank's half
    const pw = h.projWidth();
    const cd = h.convDim();
    _ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1);
    if (self.hooks.tree_parents != null) {
        if (self.lanes.len != 0 or h.eql(.half)) return error.TreesNotBuilt;
        try self.copy(keep.proj, s.proj, n * pw * 2);
        var f: cuda.Args = .{};
        for ([_]u64{ s.proj, self.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, s.gq, s.gk, s.gv, s.ggb, s.tree_desc }) |v| f.add(v);
        try cuda.launch.launch(self.k.gdn_front_tree, .{ .grid = .{ .x = @intCast(n), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, self.stream, &f);
        var a: cuda.Args = .{};
        for ([_]u64{ s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, s.tree_desc, s.ys }) |v| a.add(v);
        try cuda.launch.launch(self.k.gdn_rows_tree, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, self.stream, &a);
        try gdn_fused.norm(g.norm, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, h);
        self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
        return;
    }
    // conv, norms, gates, recurrence, gated norm in one block (fn_gdn_fused): only a pass that keeps a mark's state on
    const decode = gdn_fused.decodeOn() and keep.log == 0;
    const fused = self.lanes.len == 0 and (marks.inPass(self) or decode) and self.k.forms.gdn_fused;
    // a lone pass's conv-window step and keep copies inside its gated norm (fn_gdn_norm_shift: whole heads, rows in
    const carried = self.lanes.len == 0 and !fused and gdn_fused.normShiftOn() and h.eql(.full) and s.proj % 16 == 0 and keep.proj % 16 == 0;
    // a lone pass keeps its projection and conv window; a shared pass keeps each lane's own
    if (self.lanes.len == 0 and !carried) {
        try self.copy(keep.proj, s.proj, n * pw * 2);
        try self.copy(keep.hist, self.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
    }
    const cuts = try marks.cuts(self, li, fused);
    if (fused and keep.log != 0) return error.UnexpectedTensor;
    // a shared round whose lanes take fn_gdn_fused (cuda_gdn_fused.lanes: the whole block, their norms with it)
    const lanes_fused = self.lanes.len > 0 and !self.prompt_lanes and try gdn_fused.lanes(self, lw, layer, li);
    // a shared round's steps in one launch each (with normShiftOn its gated norm too), else the lane loop below
    const ran: gdn_lanes.Ran = if (self.lanes.len > 0 and !lanes_fused and !self.prompt_lanes) try gdn_lanes.once(self, lw, layer, li) else .none;
    const use_q4_bf16_gdn = self.k.gdnLayerDtype(li) == .fp32 and self.lanes.len == 0 and keep.log == 0 and !fused and !carried and
        n >= 64 and parts.chainTprKhBf16(h, self.k.sms) and
        !(parts.chainChunk(h, n) or (self.hooks.prompt and self.pos0 >= 64 and (self.pos0 & 31) == 0 and (h.eql(.full) or h.eql(.half)) and parts.chunkOn())) and
        s.proj % 16 == 0 and s.gv % 16 == 0 and s.ys % 16 == 0 and s.gout % 8 == 0 and
        lw.cw.ptr % 8 == 0 and lw.norm.ptr % 8 == 0 and self.seq.conv[li].ptr % 8 == 0 and
        self.k.gdn_q4_bf16 != null;
    if (fused) {
        // the three in one kernel a value head: the same per-row op sequences, no fp32 rows through memory
        const st = self.seq.state[li].ptr;
        const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
        try gdn_fused.launch(g.fused, self.stream, in, n, s.gout, s.gxs);
    } else if (self.lanes.len == 0 and keep.log != 0) {
        // pending rows (one GPU, whole heads: --tp refuses them): the window goes into the log after them
        try late.front(self.k, self.stream, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, keep);
        try late.chain(self.k, self.stream, s.gq, keep, self.seq.state[li].ptr, n, s.ys, li);
    } else if (use_q4_bf16_gdn) {
        const q4 = self.k.gdn_q4_bf16.?;
        var f: cuda.Args = .{};
        inline for (.{ s.proj, self.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, s.gq, s.gk, s.gv, s.ggb }) |v| f.add(v);
        f.add(cint(n));
        try cuda.launch.launch(q4.front_bf16v, .{ .grid = .{ .x = @intCast(cdiv(n, 32)), .y = 2 * h.nk + h.nv }, .block = .{ .x = 128 } }, self.stream, &f);
        var a: cuda.Args = .{};
        inline for (.{ s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, if (keep.state_out != 0) keep.state_out else self.seq.state[li].ptr }) |v| a.add(v);
        a.add(cint(n));
        a.add(s.ys);
        if (self.k.sms == 48) {
            try cuda.launch.launch(q4.chain_kh48_bf16, parts.chainTprKh48Bf16Config(), self.stream, &a);
        } else {
            a.add(cint(parts.chainTprKhBf16Cpk(self.k.sms)));
            try cuda.launch.launch(q4.chain_kh_bf16, parts.chainTprKhBf16Config(self.k.sms), self.stream, &a);
        }
    } else if (self.lanes.len == 0) {
        try front(self, g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
        try chain(self, g, h, li, s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, keep.state_out, self.pos0, n, s.ys);
    } else if (!lanes_fused and ran == .none) {
        // shared rounds: each lane's rows kept, fronted and chained on its own conv window and state
        var row0: usize = 0;
        for (self.lanes) |l| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            const proj = s.proj + row0 * pw * 2;
            const qk = row0 * h.nk * gdn.dk * 4;
            const v = row0 * h.valueDim() * 4;
            const gb = row0 * h.nv * 2 * 4;
            try self.copy(lk.proj, proj, l.rows * pw * 2);
            try self.copy(lk.hist, l.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
            if (lk.log != 0) {
                try late.front(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
                try late.chain(self.k, self.stream, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v, li);
            } else {
                try front(self, g, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb);
                try chain(self, g, h, li, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb, l.seq.state[li].ptr, lk.state_out, l.pos, l.rows, s.ys + v);
            }
            // the lane's conv window moves on now: the gated norm below reads none of it
            try self.shiftWindow(l.seq.conv[li].ptr, proj, pw, l.rows, gdn.taps - 1, cd);
            row0 += l.rows;
        }
    }
    if (carried) {
        try gdn_fused.normShift(self.k.norm_shift, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, self.seq.conv[li].ptr, keep.proj, keep.hist);
    } else if (!fused and !lanes_fused and ran != .normed) {
        if (use_q4_bf16_gdn) {
            const q4 = self.k.gdn_q4_bf16.?;
            var nb: cuda.Args = .{};
            inline for (.{ s.ys, s.proj, lw.norm.ptr }) |v| nb.add(v);
            nb.add(wt.eps);
            inline for (.{ s.gout, s.gxs }) |v| nb.add(v);
            nb.add(cint(n));
            try cuda.launch.launch(q4.norm_bf16, .{ .grid = .{ .x = @intCast(cdiv(n, 16)), .y = h.nv }, .block = .{ .x = 128 } }, self.stream, &nb);
        } else if (h.eql(.half)) {
            var nb: cuda.Args = .{};
            inline for (.{ s.ys, s.proj, lw.norm.ptr }) |v| nb.add(v);
            nb.add(wt.eps);
            inline for (.{ s.gout, s.gxs }) |v| nb.add(v);
            nb.add(cint(n));
            nb.add(cint(0));
            try cuda.launch.launch(self.k.gdn_b3.norm_h8, .{ .grid = .{ .x = @intCast(cdiv(n, 4)), .y = h.nv }, .block = .{ .x = 128 } }, self.stream, &nb);
        } else try gdn_fused.norm(g.norm, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, h);
    }
    if (self.lanes.len == 0 and !carried) try self.shiftWindow(self.seq.conv[li].ptr, s.proj, pw, n, gdn.taps - 1, cd);
    self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
}

/// fn_gdn_front over `rows` projection rows after the conv window `conv`.
fn front(self: anytype, g: *const Gdn, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
    var f: cuda.Args = .{};
    f.add(proj);
    f.add(conv);
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(gq);
    f.add(gk);
    f.add(gv);
    f.add(ggb);
    if (lw.heads.eql(.half)) {
        f.add(cint(rows));
        f.add(cint(0));
        return cuda.launch.launch(self.k.gdn_b3.front_h8, .{ .grid = .{ .x = @intCast(cdiv(rows, 32)), .y = 2 * lw.heads.nk + lw.heads.nv }, .block = .{ .x = 128 } }, self.stream, &f);
    }
    try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(rows), .y = lw.heads.nk + lw.heads.nv }, .block = .{ .x = 256 } }, self.stream, &f);
}

/// fn_gdn_rows over `rows` rows from `state`, in place or (state_out) to fn_gdn_rows_to's; readouts into ys.
fn chain(self: anytype, g: *const Gdn, h: Heads, li: usize, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, pos0: usize, rows: usize, ys: u64) !void {
    var a: cuda.Args = .{};
    a.add(gq);
    a.add(gk);
    a.add(gv);
    a.add(ggb);
    a.add(state);
    const use_chunk = self.k.gdnLayerDtype(li) == .fp32 and (parts.chainChunk(h, rows) or
        (self.hooks.prompt and pos0 >= 64 and (pos0 & 31) == 0 and (h.eql(.full) or h.eql(.half)) and parts.chunkOn()));
    if (use_chunk) {
        if (h.eql(.half) and !parts.chunkPlant() and self.s.gdn_ws != 0 and rows <= self.s.cap) {
            const nch = cdiv(rows, 32);
            const sc = parts.makeGdnChunkScratch(self.s.gdn_ws, rows);
            var ga: cuda.Args = .{};
            ga.add(gq);
            ga.add(gk);
            ga.add(ggb);
            ga.add(sc);
            ga.add(cint(rows));
            try cuda.launch.launch(self.k.gdn_b3.chunk_gram_h8, .{ .grid = .{ .x = h.nk, .y = @intCast(nch) }, .block = .{ .x = 192 }, .shared = parts.gdn_b3_gram_smem }, self.stream, &ga);
            var sa: cuda.Args = .{};
            sa.add(sc);
            sa.add(gv);
            sa.add(state);
            sa.add(if (state_out != 0) state_out else state);
            sa.add(cint(rows));
            sa.add(ys);
            sa.add(cint(0));
            sa.add(cint(0));
            if (glue_fns.gdnKheadOn()) {
                return cuda.launch.launch(self.k.gdn_b3.chunk_scan_kh_k2, .{ .grid = .{ .x = h.nk, .y = 8 }, .block = .{ .x = 192 }, .shared = parts.gdn_b3_kh_smem }, self.stream, &sa);
            }
            return cuda.launch.launch(self.k.gdn_b3.chunk_scan_v4, .{ .grid = .{ .x = h.nv, .y = 4 }, .block = .{ .x = 64 }, .shared = parts.gdn_b3_v4_smem }, self.stream, &sa);
        }
        // the chunked tensor-core form: 48 CTAs full (8 warps), 24x2 CTAs on _h8 (4 warps each, bit-identical)
        a.add(if (state_out != 0) state_out else state);
        a.add(cint(rows));
        a.add(ys);
        a.add(cint(@intFromBool(parts.chunkPlant())));
        const splits: u32 = if (h.eql(.half)) 2 else 1;
        const smem: u32 = if (h.eql(.half)) parts.chain_chunk_h8_smem else parts.chain_chunk_smem;
        return cuda.launch.launch(g.chain_chunk, .{ .grid = .{ .x = h.nv, .y = splits }, .block = .{ .x = parts.chain_chunk_threads / splits }, .shared = smem }, self.stream, &a);
    }
    if (rows >= 64) {
        a.add(if (state_out != 0) state_out else state);
        a.add(cint(rows));
        a.add(ys);
        if (parts.chainTprKh48(h, self.k.sms)) {
            if (self.k.chainTprKh48Layer(li)) |f_kh48| {
                return cuda.launch.launch(f_kh48, parts.chainTprKh48Config(), self.stream, &a);
            }
        }
        // a range of state rows a block, one an SM, four threads a row (fn_gdn_chain_tpr), fn_gdn_rows' bits; in place
        const range = parts.chainTprRows(h.nv, self.k.sms);
        a.add(cint(range));
        const f = if (parts.chainTprShort(h, rows)) g.chain_tpr_short else g.chain_tpr;
        return cuda.launch.launch(f, parts.chainTpr(h.nv, range), self.stream, &a);
    }
    if (state_out != 0) a.add(state_out);
    a.add(cint(rows));
    a.add(ys);
    try cuda.launch.launch(if (state_out != 0) g.chain_to else g.chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, self.stream, &a);
}
