//! A shared pass's DeltaNet steps over its lanes in one launch each (fn_gdn_lanes_*; TF_FLASHNEXT_GDN_LANES=0: off).
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const LayerKeep = parts.LayerKeep;
const Layer = @import("cuda_prompt_load.zig").Layer;
const gdn_fused = @import("cuda_gdn_fused.zig");
const wt = @import("cuda_prompt_wt.zig");
const eps = wt.eps;
const max_staged_rows = @import("cuda_mtp.zig").max_rows;

/// A shared pass's lanes for the one-launch DeltaNet steps (fn_lanes::Lane / Lanes in flashnext_batch.cu, by value).
pub const GdnLane = extern struct { proj: u64 = 0, conv: u64 = 0, state: u64 = 0, state_out: u64 = 0, log: u64 = 0, ctl: u64 = 0, keep_proj: u64 = 0, keep_hist: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
pub const gdn_lanes_max = 16;
pub const gdn_lanes_max_p = 64;
pub const GdnLanes = extern struct { l: [gdn_lanes_max]GdnLane = @splat(.{}), n: c_int = 0 };
pub const GdnLanesP = extern struct { l: [gdn_lanes_max_p]GdnLane = @splat(.{}), n: c_int = 0 };
/// Batched PLE lane descriptor (fn_lanes::PleLane / PleLanes in flashnext_gdn_lanes.cuh).
pub const PleLane = extern struct { tail: u64 = 0, keep_tail: u64 = 0, keep_nrow: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
pub const PleLanes = extern struct { l: [gdn_lanes_max_p]PleLane = @splat(.{}), n: c_int = 0, _pad: [3]c_int = .{ 0, 0, 0 } };
/// Byte offset of PleLanes inside Scratch.gdn_lanes_tab (after all linear layers' GdnLanesP tables).
pub const ple_off: usize = wt.linear_n * @sizeOf(GdnLanesP);

comptime {
    std.debug.assert(@sizeOf(GdnLane) == 72 and @sizeOf(GdnLanes) == 1160 and @sizeOf(GdnLanesP) == 4616);
    std.debug.assert(@sizeOf(PleLane) == 32 and @sizeOf(PleLanes) == 2064);
    std.debug.assert(ple_off + @sizeOf(PleLanes) <= parts.gdn_lanes_bytes);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// TF_FLASHNEXT_GDN_LANES=0: a shared pass's DeltaNet steps a lane at a time (default: one launch a step).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_LANES", true) catch true;
}

/// TF_FLASHNEXT_SHARED_GRAPH_STAGE=0: keep per-lane structs by value instead of staging GDN+PLE tables on device.
pub fn stageOn() bool {
    return true;
}

/// TF_FLASHNEXT_ROLLBACK_STAGE=0: keep eager rollbackMany + per-lane PLE DtoD copies (default 1: fused PLE saves
pub fn rollbackStageOn() bool {
    return true;
}

/// True when a shared verify pass can stage all 36 GdnLanes + PleLanes onto device so SharedKey replays across
pub fn canStage(lanes: []const parts.Lane, s: *const parts.Scratch, m: parts.Model, prompt_lanes: bool, tp1_verify: bool) bool {
    if (!stageOn() or prompt_lanes or !on() or gdn_fused.takes()) return false;
    const one_verify = @import("dflash.zig").overlapOptOn() and m.tp2 != null and lanes.len == 1 and lanes[0].keep != null;
    const min_lanes: usize = if (one_verify) 1 else 2;
    if (lanes.len < min_lanes or lanes.len > gdn_lanes_max or m.collective != null) return false;
    if (m.tp2 == null and (!tp1_verify or !gdn_fused.normShiftOn())) return false;
    if (s.gdn_lanes_tab == 0 or s.proj % 16 != 0) return false;
    if (m.layers.len == 0) return false;
    const h0 = m.layers[0].heads;
    if (!h0.eql(.half) and !h0.eql(.full) and !(tp1_verify and h0.eql(.qwen4_moe))) return false;
    for (m.layers) |*lw| if (lw.linear and !lw.heads.eql(h0)) return false;
    const pw = h0.projWidth();
    for (lanes) |l| {
        if (l.rows == 0 or l.rows > max_staged_rows) return false;
        for (m.layers, 0..) |*lw, layer| {
            if (!lw.linear) continue;
            const li = wt.linearIndex(layer);
            if (li >= wt.linear_n or li >= l.seq.conv.len or li >= l.seq.state.len) return false;
            if (l.seq.conv[li].ptr % 16 != 0) return false;
            if (l.keep) |kp| {
                const lk = kp.layers[layer];
                if (lk.log != 0 or lk.proj % 16 != 0 or lk.hist % 16 != 0) return false;
            }
        }
    }
    return (pw * 2) % 16 == 0;
}

/// Bucketed grid.x row cap for staged shared-graph launches (8 covers all DFlash2 rounds without 4x empty CTAs).
pub fn stagedRowCap(lanes: []const parts.Lane) u32 {
    var m: usize = 0;
    for (lanes) |l| m = @max(m, l.rows);
    return if (m <= 8) 8 else if (m <= 16) 16 else @intCast(max_staged_rows);
}

/// Uploads the linear layers' GdnLanes and the PleLanes into Scratch.gdn_lanes_tab when eligible.
pub fn stageGdn(self: anytype) !void {
    self.lanes_gdn_staged = false;
    self.lanes_gdn_keep = false;
    self.lanes_gdn_row_cap = 8;
    if (!self.lanes_attn or !canStage(self.lanes, self.s, self.m, self.prompt_lanes, self.stage_tp1_verify)) return;
    const s = self.s;
    const buf = s.hostGdnLanes();
    @memset(buf, 0);
    const tabs: []GdnLanesP = @alignCast(std.mem.bytesAsSlice(GdnLanesP, buf[0..ple_off]));
    const pw = self.m.layers[0].heads.projWidth();
    var has_keep = false;
    for (self.m.layers, 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const li = wt.linearIndex(layer);
        var t: GdnLanesP = .{ .n = @intCast(self.lanes.len) };
        var row0: usize = 0;
        for (self.lanes, t.l[0..self.lanes.len]) |l, *x| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            if (lk.log != 0 and lk.state_out != 0) return error.UnexpectedTensor;
            x.* = .{
                .proj = s.proj + row0 * pw * 2,
                .conv = l.seq.conv[li].ptr,
                .state = l.seq.state[li].ptr,
                .state_out = lk.state_out,
                .log = lk.log,
                .ctl = lk.log_ctl,
                .keep_proj = lk.proj,
                .keep_hist = lk.hist,
                .row0 = @intCast(row0),
                .rows = @intCast(l.rows),
            };
            has_keep = has_keep or lk.proj != 0 or lk.hist != 0;
            row0 += l.rows;
        }
        tabs[li] = t;
    }
    var pt: PleLanes = .{ .n = @intCast(self.lanes.len) };
    const fuse_ple = rollbackStageOn();
    var row0: usize = 0;
    for (self.lanes, pt.l[0..self.lanes.len]) |l, *x| {
        const keep_tail: u64 = if (fuse_ple) (if (l.keep) |kp| kp.ple_tail else 0) else 0;
        const keep_nrow: u64 = if (fuse_ple) (if (l.keep) |kp| kp.ple_nrow else 0) else 0;
        x.* = .{ .tail = l.seq.tail.ptr, .keep_tail = keep_tail, .keep_nrow = keep_nrow, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
        row0 += l.rows;
    }
    @memcpy(buf[ple_off..][0..@sizeOf(PleLanes)], std.mem.asBytes(&pt));
    try self.upload(s.gdn_lanes_tab, buf);
    self.lanes_gdn_staged = true;
    self.lanes_gdn_keep = has_keep;
    self.lanes_gdn_row_cap = stagedRowCap(self.lanes);
}

/// True when a >16-lane shared pass (c=17..64) can stage GdnLanesP tables on device to avoid per-lane fallback.
pub fn canStageWide(lanes: []const parts.Lane, s: *const parts.Scratch, m: parts.Model, prompt_lanes: bool) bool {
    if (prompt_lanes or !on() or gdn_fused.takes()) return false;
    if (lanes.len <= gdn_lanes_max or lanes.len > gdn_lanes_max_p or m.collective != null) return false;
    if (s.gdn_lanes_tab == 0 or s.host == null or s.staging == null or s.proj % 16 != 0) return false;
    if (m.layers.len == 0) return false;
    for (m.layers, 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const li = wt.linearIndex(layer);
        if (li >= wt.linear_n) return false;
        if (!lw.heads.eql(.full) and !lw.heads.eql(.half) and !lw.heads.eql(.qwen4_moe)) return false;
        if ((lw.heads.projWidth() * 2) % 16 != 0) return false;
        for (lanes) |l| {
            if (l.rows == 0 or l.rows >= 64) return false;
            if (li >= l.seq.conv.len or li >= l.seq.state.len) return false;
            if (l.seq.conv[li].ptr % 16 != 0) return false;
            if (l.keep) |kp| {
                const lk = kp.layers[layer];
                if (lk.log != 0 or lk.proj % 16 != 0 or lk.hist % 16 != 0) return false;
            }
        }
    }
    return true;
}

/// Uploads the linear layers' GdnLanesP tables into Scratch.gdn_lanes_tab for c=17..64 passes.
pub fn stageGdnWide(self: anytype) !void {
    self.lanes_gdn_wide = false;
    if (!canStageWide(self.lanes, self.s, self.m, self.prompt_lanes)) return;
    const s = self.s;
    const buf = s.hostGdnLanes();
    const tabs: []GdnLanesP = @alignCast(std.mem.bytesAsSlice(GdnLanesP, buf[0..ple_off]));
    var max_li: usize = 0;
    for (self.m.layers, 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const li = wt.linearIndex(layer);
        const pw = lw.heads.projWidth();
        var t: GdnLanesP = .{ .n = @intCast(self.lanes.len) };
        var row0: usize = 0;
        for (self.lanes, t.l[0..self.lanes.len]) |l, *x| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            if (lk.log != 0 and lk.state_out != 0) return error.UnexpectedTensor;
            x.* = .{
                .proj = s.proj + row0 * pw * 2,
                .conv = l.seq.conv[li].ptr,
                .state = l.seq.state[li].ptr,
                .state_out = lk.state_out,
                .log = lk.log,
                .ctl = lk.log_ctl,
                .keep_proj = lk.proj,
                .keep_hist = lk.hist,
                .row0 = @intCast(row0),
                .rows = @intCast(l.rows),
            };
            row0 += l.rows;
        }
        tabs[li] = t;
        max_li = @max(max_li, li + 1);
    }
    if (max_li == 0) return;
    var pt: PleLanes = .{ .n = @intCast(self.lanes.len) };
    const fuse_ple = rollbackStageOn();
    var ple_row0: usize = 0;
    for (self.lanes, pt.l[0..self.lanes.len]) |l, *x| {
        const keep_tail: u64 = if (fuse_ple) (if (l.keep) |kp| kp.ple_tail else 0) else 0;
        const keep_nrow: u64 = if (fuse_ple) (if (l.keep) |kp| kp.ple_nrow else 0) else 0;
        x.* = .{ .tail = l.seq.tail.ptr, .keep_tail = keep_tail, .keep_nrow = keep_nrow, .row0 = @intCast(ple_row0), .rows = @intCast(l.rows) };
        ple_row0 += l.rows;
    }
    @memcpy(buf[ple_off..][0..@sizeOf(PleLanes)], std.mem.asBytes(&pt));
    try self.upload(s.gdn_lanes_tab, buf[0 .. max_li * @sizeOf(GdnLanesP)]);
    try self.upload(s.gdn_lanes_tab + ple_off, buf[ple_off..][0..@sizeOf(PleLanes)]);
    self.lanes_gdn_wide = true;
}

/// What once() ran: nothing (the caller loops: off, one lane, many, TP), the DeltaNet steps (the caller runs the gated
pub const Ran = enum { none, steps, normed };

/// A shared pass's DeltaNet steps, one launch each.
pub fn once(self: anytype, lw: *const Layer, layer: usize, li: usize) !Ran {
    const h = lw.heads;
    // pending rows run whole heads only (--tp refuses them): neither these launches nor the caller's loop take them
    if (!h.eql(.full)) for (self.lanes) |l| {
        if (l.keep) |kp| if (kp.layers[layer].log != 0) return error.UnexpectedTensor;
    };
    const has_tp2 = if (comptime @hasField(@TypeOf(self.m), "tp2")) self.m.tp2 != null else false;
    const one_verify = @import("dflash.zig").overlapOptOn() and has_tp2 and self.lanes.len == 1 and self.lanes[0].keep != null;
    const min_lanes: usize = if (one_verify) 1 else 2;
    const wide = if (comptime @hasField(std.meta.Child(@TypeOf(self)), "lanes_gdn_wide")) self.lanes_gdn_wide else false;
    const max_l: usize = if (wide) gdn_lanes_max_p else gdn_lanes_max;
    if (!on() or self.lanes.len < min_lanes or self.lanes.len > max_l or self.m.collective != null) return .none;
    const KType = if (@typeInfo(@TypeOf(self.k)) == .pointer) std.meta.Child(@TypeOf(self.k)) else @TypeOf(self.k);
    const g = if (comptime @hasDecl(KType, "gdnSetLayer")) try self.k.gdnSetLayer(h, li) else try self.k.gdnSet(h);
    const s = self.s;
    const n: u32 = @intCast(self.lanes.len);
    if (comptime @hasField(std.meta.Child(@TypeOf(self)), "lanes_gdn_staged")) {
        if (self.lanes_gdn_staged) {
            const tab_ptr: u64 = s.gdn_lanes_tab + li * @sizeOf(GdnLanesP);
            const carried = gdn_fused.normShiftOn();
            const nl: u32 = if (@import("cuda_window_graph.zig").sharedFlexOn()) @import("cuda_batch_lanes.zig").bucketLanes(self.lanes.len) else n;
            if (self.lanes_gdn_keep and !carried) {
                var a: cuda.Args = .{};
                a.add(tab_ptr);
                try cuda.launch.launch(g.lanes_keep_p, .{ .grid = .{ .x = 64, .y = nl }, .block = .{ .x = 256 } }, self.stream, &a);
            }
            var f: cuda.Args = .{};
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(s.gq);
            f.add(s.gk);
            f.add(s.gv);
            f.add(s.ggb);
            f.add(cint(parts.late_rows));
            f.add(tab_ptr);
            try cuda.launch.launch(g.lanes_front_p, .{ .grid = .{ .x = self.lanes_gdn_row_cap, .y = h.nk + h.nv, .z = nl }, .block = .{ .x = 256 } }, self.stream, &f);
            var c: cuda.Args = .{};
            c.add(s.gq);
            c.add(s.gk);
            c.add(s.gv);
            c.add(s.ggb);
            c.add(s.ys);
            c.add(cint(parts.late_rows));
            c.add(cint(parts.lateStore()));
            c.add(tab_ptr);
            try cuda.launch.launch(g.lanes_chain_p, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16, .z = nl }, .block = .{ .x = 128 } }, self.stream, &c);
            if (carried) {
                var b: cuda.Args = .{};
                for ([_]u64{ s.ys, s.proj, lw.norm.ptr }) |v| b.add(v);
                b.add(eps);
                b.add(s.gout);
                b.add(s.gxs);
                b.add(tab_ptr);
                try cuda.launch.launch(g.lanes_norm_p, .{ .grid = .{ .x = @intCast(self.rows), .y = h.nv }, .block = .{ .x = gdn.dv } }, self.stream, &b);
                return .normed;
            }
            var w: cuda.Args = .{};
            w.add(tab_ptr);
            try cuda.launch.launch(g.lanes_shift_p, .{ .grid = .{ .x = @intCast((h.convDim() + 255) / 256), .y = nl }, .block = .{ .x = 256 } }, self.stream, &w);
            return .steps;
        }
    }
    if (wide) {
        const tab_ptr: u64 = s.gdn_lanes_tab + li * @sizeOf(GdnLanesP);
        var row0: usize = 0;
        var widest: usize = 0;
        var keeps = false;
        for (self.lanes) |l| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            keeps = keeps or lk.proj != 0 or lk.hist != 0;
            widest = @max(widest, l.rows);
            row0 += l.rows;
        }
        const carried = gdn_fused.normShiftOn();
        if (keeps and !carried) {
            var a: cuda.Args = .{};
            a.add(tab_ptr);
            try cuda.launch.launch(g.lanes_keep_p, .{ .grid = .{ .x = 64, .y = n }, .block = .{ .x = 256 } }, self.stream, &a);
        }
        var f: cuda.Args = .{};
        f.add(lw.cw.ptr);
        f.add(lw.a_log.ptr);
        f.add(lw.dt.ptr);
        f.add(s.gq);
        f.add(s.gk);
        f.add(s.gv);
        f.add(s.ggb);
        f.add(cint(parts.late_rows));
        f.add(tab_ptr);
        try cuda.launch.launch(g.lanes_front_p, .{ .grid = .{ .x = @intCast(widest), .y = h.nk + h.nv, .z = n }, .block = .{ .x = 256 } }, self.stream, &f);
        var c: cuda.Args = .{};
        c.add(s.gq);
        c.add(s.gk);
        c.add(s.gv);
        c.add(s.ggb);
        c.add(s.ys);
        c.add(cint(parts.late_rows));
        c.add(cint(parts.lateStore()));
        c.add(tab_ptr);
        try cuda.launch.launch(g.lanes_chain_p, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16, .z = n }, .block = .{ .x = 128 } }, self.stream, &c);
        if (carried) {
            var b: cuda.Args = .{};
            for ([_]u64{ s.ys, s.proj, lw.norm.ptr }) |v| b.add(v);
            b.add(eps);
            b.add(s.gout);
            b.add(s.gxs);
            b.add(tab_ptr);
            try cuda.launch.launch(g.lanes_norm_p, .{ .grid = .{ .x = @intCast(row0), .y = h.nv }, .block = .{ .x = gdn.dv } }, self.stream, &b);
            return .normed;
        }
        var w: cuda.Args = .{};
        w.add(tab_ptr);
        try cuda.launch.launch(g.lanes_shift_p, .{ .grid = .{ .x = @intCast((h.convDim() + 255) / 256), .y = n }, .block = .{ .x = 256 } }, self.stream, &w);
        return .steps;
    }
    const pw = h.projWidth();
    var t: GdnLanes = .{ .n = @intCast(self.lanes.len) };
    var row0: usize = 0;
    var widest: usize = 0;
    var keeps = false;
    for (self.lanes, t.l[0..self.lanes.len]) |l, *x| {
        if (l.rows >= 64) return .none;
        const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        if (lk.log != 0 and lk.state_out != 0) return error.UnexpectedTensor;
        const proj = s.proj + row0 * pw * 2;
        for ([_]u64{ proj, l.seq.conv[li].ptr, lk.proj, lk.hist }) |p| if (p % 16 != 0) return .none;
        x.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .state = l.seq.state[li].ptr, .state_out = lk.state_out, .log = lk.log, .ctl = lk.log_ctl, .keep_proj = lk.proj, .keep_hist = lk.hist, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
        keeps = keeps or lk.proj != 0 or lk.hist != 0;
        widest = @max(widest, l.rows);
        row0 += l.rows;
    }
    // the gated norm carrying the keeps and window steps: whole heads and half heads (_h8)
    const carried = gdn_fused.normShiftOn();
    if (keeps and !carried) {
        var a: cuda.Args = .{};
        a.add(t);
        try cuda.launch.launch(g.lanes_keep, .{ .grid = .{ .x = 64, .y = n }, .block = .{ .x = 256 } }, self.stream, &a);
    }
    var f: cuda.Args = .{};
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(s.gq);
    f.add(s.gk);
    f.add(s.gv);
    f.add(s.ggb);
    f.add(cint(parts.late_rows));
    f.add(t);
    try cuda.launch.launch(g.lanes_front, .{ .grid = .{ .x = @intCast(widest), .y = h.nk + h.nv, .z = n }, .block = .{ .x = 256 } }, self.stream, &f);
    var c: cuda.Args = .{};
    c.add(s.gq);
    c.add(s.gk);
    c.add(s.gv);
    c.add(s.ggb);
    c.add(s.ys);
    c.add(cint(parts.late_rows));
    c.add(cint(parts.lateStore()));
    c.add(t);
    try cuda.launch.launch(g.lanes_chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16, .z = n }, .block = .{ .x = 128 } }, self.stream, &c);
    if (carried) {
        // the gated norm over the pass's rows, then each lane's keep and window step (fn_gdn_lanes_norm{,_h8})
        var b: cuda.Args = .{};
        for ([_]u64{ s.ys, s.proj, lw.norm.ptr }) |v| b.add(v);
        b.add(eps);
        b.add(s.gout);
        b.add(s.gxs);
        b.add(t);
        try cuda.launch.launch(g.lanes_norm, .{ .grid = .{ .x = @intCast(row0), .y = h.nv }, .block = .{ .x = gdn.dv } }, self.stream, &b);
        return .normed;
    }
    var w: cuda.Args = .{};
    w.add(t);
    try cuda.launch.launch(g.lanes_shift, .{ .grid = .{ .x = @intCast((h.convDim() + 255) / 256), .y = n }, .block = .{ .x = 256 } }, self.stream, &w);
    return .steps;
}

test {
    _ = @import("cuda_batch_gdn_lanes_test.zig");
}
