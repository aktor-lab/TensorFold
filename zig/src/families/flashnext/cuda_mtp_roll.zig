//! A partial keep: the kept rows replayed over the DeltaNet layers (as a graph), or moved on with pending rows.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const window_graph = @import("cuda_window_graph.zig");
const lockstep = @import("cuda_lockstep.zig");
const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
const std = @import("std");

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// fn_late_roll: each DeltaNet layer's conv window and the n-gram tail from their saved copies, `keep` rows on.
pub fn lateRoll(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    try o.e.joinRollback();
    var t: parts.RollJobs = .{};
    var n: usize = 0;
    for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const lk = d.keep.layers[layer];
        t.j[n] = .{ .win = seq.conv[n].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(seq.heads.projWidth()), .taps = @intCast(gdn.taps - 1), .c = @intCast(seq.heads.convDim()) };
        n += 1;
    }
    t.j[n] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(seq.heads.wide()), .taps = @intCast(wt.ple_tail_n), .c = @intCast(seq.heads.wide()) };
    n += 1;
    t.n = @intCast(n);
    var a: cuda.Args = .{};
    a.add(t);
    a.add(cint(keep));
    const widest = @max(seq.heads.convDim(), seq.heads.wide());
    try cuda.launch.launch(o.e.batch_k.late_roll, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
}

/// The kept rows replayed on the window's start state (device work alone: a graph holds it).
const Replay = struct {
    e: *prompt.Engine,
    st: cuda.Stream,
    s: *parts.Scratch,
    seq: *prompt.Seq,
    d: *Draft,
    keep: usize,

    pub fn run(r: @This()) !void {
        const k = &r.e.batch_k;
        const rs = r.s;
        try copyAsync(r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.tail_at, wt.ple_tail_n * r.seq.heads.wide() * 2);
        try shift(k, r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.nrow_at, r.seq.heads.wide(), r.keep, wt.ple_tail_n, r.seq.heads.wide());
        var li: usize = 0;
        for (r.e.layers[0..r.e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            defer li += 1;
            // the sequence's state is still the window's start (the pass wrote its end state to the spare)
            const lk = r.d.keep.layers[layer];
            const h = lw.heads;
            const g = try k.gdnSetLayer(h, li);
            try copyAsync(r.st, r.seq.conv[li].ptr, lk.hist, r.d.layout.conv);
            var f: cuda.Args = .{};
            for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, rs.gq, rs.gk, rs.gv, rs.ggb }) |v| f.add(v);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(r.keep), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ rs.gq, rs.gk, rs.gv, rs.ggb, r.seq.state[li].ptr }) |v| a.add(v);
            a.add(cint(r.keep));
            a.add(rs.ys);
            try cuda.launch.launch(g.chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, r.st, &a);
            try shift(k, r.st, r.seq.conv[li].ptr, lk.proj, h.projWidth(), r.keep, gdn.taps - 1, h.convDim());
        }
    }
};

/// Lanes the batched replay takes at once (fn_gdn_lanes_*'s table).
pub const lanes_max = gdn_lanes.gdn_lanes_max;

/// Device-staged batched rollback over 1..16 lanes: 36x (front_p + chain_p) + 1x vectorized roll_p in one CUDA graph.
const StagedReplay = struct {
    e: *prompt.Engine,
    s: *parts.Scratch,
    st: cuda.Stream,
    row_cap: u32,
    nl: u32,
    n_linear: usize,
    heads: @import("cuda_heads.zig").Heads,

    pub fn run(r: @This()) !void {
        const k = &r.e.batch_k;
        const g_roll = try k.gdnSet(r.heads);
        const nl: u32 = r.nl;
        var li: usize = 0;
        for (r.e.layers[0..r.e.n_layers]) |*lw| {
            if (!lw.linear) continue;
            defer li += 1;
            const g = try k.gdnSetLayer(r.heads, li);
            const tab_ptr: u64 = r.s.gdn_lanes_tab + li * @sizeOf(gdn_lanes.GdnLanesP);
            var f: cuda.Args = .{};
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(r.s.gq);
            f.add(r.s.gk);
            f.add(r.s.gv);
            f.add(r.s.ggb);
            f.add(cint(parts.late_rows));
            f.add(tab_ptr);
            try cuda.launch.launch(g.lanes_front_p, .{ .grid = .{ .x = r.row_cap, .y = r.heads.nk + r.heads.nv, .z = nl }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ r.s.gq, r.s.gk, r.s.gv, r.s.ggb, r.s.ys }) |v| a.add(v);
            a.add(cint(parts.late_rows));
            a.add(cint(parts.lateStore()));
            a.add(tab_ptr);
            try cuda.launch.launch(g.lanes_chain_p, .{ .grid = .{ .x = r.heads.nv, .y = gdn.dv / 16, .z = nl }, .block = .{ .x = 128 } }, r.st, &a);
        }
        const max_words: usize = @max(r.heads.convDim(), r.heads.wide()) * 2 / 16;
        var w: cuda.Args = .{};
        w.add(r.s.gdn_lanes_tab);
        w.add(cint(r.n_linear));
        w.add(r.s.gdn_lanes_tab + gdn_lanes.ple_off);
        w.add(cint(wt.ple_tail_n));
        w.add(cint(r.heads.wide()));
        try cuda.launch.launch(g_roll.lanes_roll_p, .{ .grid = .{ .x = @intCast((max_words + 255) / 256), .y = @intCast(r.n_linear + 1), .z = nl }, .block = .{ .x = 256 } }, r.st, &w);
    }
};

fn replayManyStaged(e: *prompt.Engine, s: *parts.Scratch, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !bool {
    const n = seqs.len;
    if (n == 0 or n > lanes_max or seqs.len != ds.len or seqs.len != keeps.len) return false;
    if (!gdn_lanes.on() or !gdn_lanes.rollbackStageOn()) return false;
    if (s.gdn_lanes_tab == 0 or s.host == null or s.staging == null) return false;
    var total: usize = 0;
    var widest: usize = 0;
    for (keeps) |c| {
        if (c == 0 or c >= 64) return false;
        total += c;
        widest = @max(widest, c);
    }
    if (total > s.cap) return false;
    var n_linear: usize = 0;
    var heads_opt: ?@import("cuda_heads.zig").Heads = null;
    for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        if (heads_opt) |h| {
            if (!lw.heads.eql(h)) return false;
        } else {
            if (!lw.heads.eql(.half) and !lw.heads.eql(.full) and !lw.heads.eql(.qwen4_moe)) return false;
            heads_opt = lw.heads;
        }
        for (seqs, ds) |q, d| {
            const lk = d.keep.layers[layer];
            if (lk.proj % 16 != 0 or lk.hist % 16 != 0 or q.conv[n_linear].ptr % 16 != 0) return false;
        }
        n_linear += 1;
    }
    const heads = heads_opt orelse return false;
    if (n_linear > wt.linear_n) return false;
    for (seqs, ds) |q, d| {
        if (q.tail.ptr % 16 != 0 or (d.saved.ptr + d.layout.tail_at) % 16 != 0 or (d.saved.ptr + d.layout.nrow_at) % 16 != 0) return false;
    }
    // Send the peer's keep frame before staging/launching locally so both ranks run rollback in parallel.
    if (lockstep.of(e)) |ls| try ls.go();
    try e.joinRollback();
    try s.ready();
    const buf = s.hostGdnLanes();
    @memset(buf, 0);
    const tabs: []gdn_lanes.GdnLanesP = @alignCast(std.mem.bytesAsSlice(gdn_lanes.GdnLanesP, buf[0..gdn_lanes.ple_off]));
    var li: usize = 0;
    for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        defer li += 1;
        var t: gdn_lanes.GdnLanesP = .{ .n = @intCast(n) };
        var row0: usize = 0;
        for (seqs, ds, keeps, t.l[0..n]) |q, d, c, *x| {
            const lk = d.keep.layers[layer];
            x.* = .{ .proj = lk.proj, .conv = lk.hist, .state = q.state[li].ptr, .keep_hist = q.conv[li].ptr, .row0 = @intCast(row0), .rows = @intCast(c) };
            row0 += c;
        }
        tabs[li] = t;
    }
    var pt: gdn_lanes.PleLanes = .{ .n = @intCast(n) };
    for (seqs, ds, keeps, pt.l[0..n]) |q, d, c, *x| {
        x.* = .{ .tail = q.tail.ptr, .keep_tail = d.saved.ptr + d.layout.tail_at, .keep_nrow = d.saved.ptr + d.layout.nrow_at, .row0 = 0, .rows = @intCast(c) };
    }
    @memcpy(buf[gdn_lanes.ple_off..][0..@sizeOf(gdn_lanes.PleLanes)], std.mem.asBytes(&pt));
    try s.upload(s.gdn_lanes_tab, buf);
    try s.uploaded();
    const row_cap: u32 = if (widest <= 8) 8 else if (widest <= 16) 16 else if (widest <= 32) 32 else 64;
    const nl: u32 = @import("cuda_batch_lanes.zig").bucketLanes(n);
    const async_side = @import("dflash.zig").overlapOptOn() and s.side != null and (n == 1 or (e.tp2 == null and e.collective == null));
    const run_st = if (async_side) s.side.?.stream else e.stream.*;
    if (async_side) {
        const sd = s.side.?;
        try sd.fork.record(e.stream.*);
        try sd.stream.wait(sd.fork);
    }
    var rspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
    if (e.stage_prof) |sp| {
        if (sp.currentSlice().len > 0) {
            rspan_opt = sp.beginGpu(.accept_rollback, run_st, if (async_side) .side_rollback else .main);
        }
    }
    const pass: StagedReplay = .{ .e = e, .s = s, .st = run_st, .row_cap = row_cap, .nl = nl, .n_linear = n_linear, .heads = heads };
    if (window_graph.enabled()) {
        const key: window_graph.RollbackManyKey = .init(row_cap, nl, n_linear, heads.nk, heads.nv, @intFromPtr(&e.layers), s);
        try e.graphs.rollback_many.run(e.gpa, run_st, key, pass);
    } else {
        try pass.run();
    }
    if (e.stage_prof) |sp| {
        if (rspan_opt) |*rspan| {
            sp.endGpu(rspan, sp.currentSlice());
            sp.noteRollbackKind(sp.currentSlice(), .gpu_replay);
        }
    }
    if (async_side) {
        try s.side.?.join.record(run_st);
        e.rollback_pending = true;
    }
    return true;
}

/// Several lanes' kept rows replayed together (TF_FLASHNEXT_WINDOW_FAST): the lone replay's arithmetic with each DeltaN
pub fn replayMany(e: anytype, s: anytype, seqs: anytype, ds: anytype, keeps: []const usize) !bool {
    if (comptime @TypeOf(e) == *prompt.Engine and @TypeOf(s) == *parts.Scratch) {
        if (try replayManyStaged(e, s, seqs, ds, keeps)) return true;
        try e.joinRollback();
    }
    const n = seqs.len;
    if (n < 2 or n > lanes_max or seqs.len != ds.len or seqs.len != keeps.len or !gdn_lanes.on()) return false;
    var total: usize = 0;
    for (keeps) |k| {
        if (k == 0 or k >= 64) return false;
        total += k;
    }
    if (total > s.cap) return false;
    // the kernels move 16 bytes a thread: every lane's rows and window copies aligned, before anything launches
    for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        for (ds) |d| {
            const lk = d.keep.layers[layer];
            if (lk.proj % 16 != 0 or lk.hist % 16 != 0) return false;
        }
    }
    const k = &e.batch_k;
    const st = e.stream.*;
    var table: gdn_lanes.GdnLanes = .{ .n = @intCast(n) };
    var widest: usize = 0;
    for (keeps) |c| widest = @max(widest, c);
    var li: usize = 0;
    var jobs: [lanes_max]parts.RollJobs = @splat(.{});
    var rolled: usize = 0;
    var convs: usize = 0;
    for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        defer li += 1;
        const h = lw.heads;
        const g = if (comptime @hasDecl(std.meta.Child(@TypeOf(k)), "gdnSetLayer")) try k.gdnSetLayer(h, li) else try k.gdnSet(h);
        var row0: usize = 0;
        for (seqs, ds, keeps, table.l[0..n], 0..) |q, d, c, *x, i| {
            const lk = d.keep.layers[layer];
            x.* = .{ .proj = lk.proj, .conv = lk.hist, .state = q.state[li].ptr, .row0 = @intCast(row0), .rows = @intCast(c) };
            jobs[i].j[li] = .{ .win = q.conv[li].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(h.projWidth()), .taps = @intCast(gdn.taps - 1), .c = @intCast(h.convDim()) };
            row0 += c;
        }
        convs = @max(convs, h.convDim());
        rolled = li + 1;
        var f: cuda.Args = .{};
        f.add(lw.cw.ptr);
        f.add(lw.a_log.ptr);
        f.add(lw.dt.ptr);
        f.add(s.gq);
        f.add(s.gk);
        f.add(s.gv);
        f.add(s.ggb);
        f.add(cint(parts.late_rows));
        f.add(table);
        try cuda.launch.launch(g.lanes_front, .{ .grid = .{ .x = @intCast(widest), .y = h.nk + h.nv, .z = @intCast(n) }, .block = .{ .x = 256 } }, st, &f);
        var a: cuda.Args = .{};
        for ([_]u64{ s.gq, s.gk, s.gv, s.ggb, s.ys }) |v| a.add(v);
        a.add(cint(parts.late_rows));
        a.add(cint(parts.lateStore()));
        a.add(table);
        try cuda.launch.launch(g.lanes_chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16, .z = @intCast(n) }, .block = .{ .x = 128 } }, st, &a);
    }
    // the windows and tails move on once every lane's front has read its saved window
    const wide = e.layers[0].heads.wide();
    const widest_c = @max(convs, wide);
    for (seqs, ds, keeps, jobs[0..n]) |q, d, c, *t| {
        t.j[rolled] = .{ .win = q.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wide) };
        t.n = @intCast(rolled + 1);
        var a: cuda.Args = .{};
        a.add(t.*);
        a.add(cint(c));
        try cuda.launch.launch(k.late_roll, .{ .grid = .{ .x = @intCast((widest_c + 255) / 256), .y = @intCast(rolled + 1) }, .block = .{ .x = 256 } }, st, &a);
    }
    return true;
}

/// The replay of `keep` kept rows launched now, no graph and so no graph action (the batched replay's fallback: both
pub fn replayEager(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    try e.joinRollback();
    var rspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
    if (e.stage_prof) |sp| {
        if (sp.currentSlice().len > 0) rspan_opt = sp.beginGpu(.accept_rollback, e.stream.*, .main);
    }
    try (Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep }).run();
    if (e.stage_prof) |sp| {
        if (rspan_opt) |*rspan| {
            sp.endGpu(rspan, sp.currentSlice());
            sp.noteRollbackKind(sp.currentSlice(), .gpu_replay);
        }
    }
}

/// The replay of `keep` kept rows; routes through staged async side-stream rollback when eligible, else ~146-launch graph.
pub fn replay(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    if (try replayManyStaged(e, s, &.{seq}, &.{d}, &.{keep})) return;
    try e.joinRollback();
    var rspan_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
    if (e.stage_prof) |sp| {
        if (sp.currentSlice().len > 0) rspan_opt = sp.beginGpu(.accept_rollback, e.stream.*, .main);
    }
    try graphed(e, s, seq, d, keep, Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep });
    if (e.stage_prof) |sp| {
        if (rspan_opt) |*rspan| {
            sp.endGpu(rspan, sp.currentSlice());
            sp.noteRollbackKind(sp.currentSlice(), .gpu_replay);
        }
    }
}

const TreeReplay = struct {
    e: *prompt.Engine,
    s: *parts.Scratch,
    seq: *prompt.Seq,
    d: *Draft,
    st: cuda.Stream,

    pub fn run(r: @This()) !void {
        const k = &r.e.batch_k;
        var jobs: parts.RollJobs = .{};
        var li: usize = 0;
        for (r.e.layers[0..r.e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            defer li += 1;
            const lk = r.d.keep.layers[layer];
            const h = lw.heads;
            var f: cuda.Args = .{};
            for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, r.s.gq, r.s.gk, r.s.gv, r.s.ggb, r.s.tree_keep }) |v| f.add(v);
            try cuda.launch.launch(k.gdn_front_path, .{ .grid = .{ .x = 16, .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ r.s.gq, r.s.gk, r.s.gv, r.s.ggb, r.seq.state[li].ptr, r.s.tree_keep, r.s.ys }) |v| a.add(v);
            try cuda.launch.launch(k.gdn_rows_path, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, r.st, &a);
            jobs.j[li] = .{ .win = r.seq.conv[li].ptr, .hist = r.seq.conv[li].ptr, .rows = lk.proj, .stride = @intCast(h.projWidth()), .taps = @intCast(gdn.taps - 1), .c = @intCast(h.convDim()) };
        }
        jobs.j[li] = .{ .win = r.seq.tail.ptr, .hist = r.seq.tail.ptr, .rows = r.d.saved.ptr + r.d.layout.nrow_at, .stride = @intCast(r.seq.heads.wide()), .taps = @intCast(wt.ple_tail_n), .c = @intCast(r.seq.heads.wide()) };
        jobs.n = @intCast(li + 1);
        const widest = @max(r.seq.heads.convDim(), r.seq.heads.wide());
        var rj: cuda.Args = .{};
        rj.add(jobs);
        rj.add(r.s.tree_keep);
        try cuda.launch.launch(k.late_roll_path, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(li + 1) }, .block = .{ .x = 256 } }, r.st, &rj);
    }
};

/// Winning-path commit for a tree verify: forks side-stream 1-graph GDN+PLE rollback right after `s.tree_keep`
/// upload so it runs in parallel with BOTH `fn_attn_keep_tree` and the next DFlash2 draft pass on main stream.
pub fn keepTree(e: *prompt.Engine, glue: *const @import("cuda_glue.zig").Glue, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, path: []const u32) !void {
    const tree_mod = @import("cuda_tree.zig");
    const kp = try tree_mod.buildKeepPath(path, d.fed0, d.rows);
    try e.joinRollback();
    try s.ready();
    const h_kp = s.hostTreeKeep();
    @memcpy(h_kp, std.mem.asBytes(&kp));
    try s.upload(s.tree_keep, h_kp);
    try s.uploaded();

    // Fork side stream BEFORE attnKeepTree (disjoint memory: GDN/PLE vs KV/IK/pooled) so both overlap immediately.
    const async_side = @import("dflash.zig").overlapOptOn() and s.side != null and e.tp2 == null and e.collective == null;
    const run_st = if (async_side) s.side.?.stream else e.stream.*;
    if (async_side) {
        const sd = s.side.?;
        try sd.fork.record(e.stream.*);
        try sd.stream.wait(sd.fork);
    }

    // Step 1: Compact KV/IK caches + pool newly completed 4-token blocks in one launch across all attention layers.
    var ak: tree_mod.AttnKeep = .{
        .kv_heads = @intCast(seq.heads.kv),
        .kv8 = @intFromBool(glue.kv8),
    };
    var ai: usize = 0;
    for (e.layers[0..e.n_layers]) |*lw| {
        if (lw.linear) continue;
        if (ai >= tree_mod.max_attn_layers) return error.UnexpectedTensor;
        ak.kc[ai] = seq.kc[ai].ptr;
        ak.vc[ai] = seq.vc[ai].ptr;
        ak.ikc[ai] = seq.ikc[ai].ptr;
        ak.pooled[ai] = seq.pooled[ai].ptr;
        ak.ik_scale[ai] = lw.ik_scale.ptr;
        ai += 1;
    }
    ak.n_layers = @intCast(ai);
    try glue.attnKeepTree(e.stream.*, ak, s.tree_keep, s.inv, wt.eps);

    // Step 2: Replay GDN state + shift conv windows & PLE tail along `path` via 1 constant CUDA graph.
    const pass: TreeReplay = .{ .e = e, .s = s, .seq = seq, .d = d, .st = run_st };
    if (window_graph.enabled()) {
        const key: window_graph.RollbackKey = .initTree(seq, d, s);
        try e.graphs.rollback.run(e.gpa, run_st, key, pass);
    } else {
        try pass.run();
    }

    if (async_side) {
        try s.side.?.join.record(run_st);
        e.rollback_pending = true;
    }
}

/// `r` (no collective runs in it) as the engine's rollback graph for these buffers and rows, or eagerly when off; at
pub fn graphed(e: anytype, s: *const parts.Scratch, seq: anytype, d: anytype, keep: usize, r: anytype) !void {
    const ls = lockstep.of(e);
    if (!window_graph.enabled()) {
        if (ls) |l| try l.go();
        return r.run();
    }
    const key: window_graph.RollbackKey = .init(seq, d, keep, s);
    const a = try lockstep.pick(ls, .rollback, &e.graphs.rollback, .{ e.gpa, key });
    if (ls) |l| try l.go();
    try e.graphs.rollback.apply(e.gpa, e.stream.*, a, key, r);
}

fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    if (n == 0) return;
    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

fn shift(k: *const parts.Kernels, st: cuda.Stream, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
    var a: cuda.Args = .{};
    a.add(win);
    a.add(rows_ptr);
    a.add(@as(c_longlong, @intCast(stride)));
    a.add(cint(n));
    a.add(cint(taps));
    a.add(cint(c));
    try cuda.launch.launch(k.shift, .{ .grid = .{ .x = @intCast((c + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
}

test {
    _ = @import("cuda_mtp_roll_test.zig");
}
