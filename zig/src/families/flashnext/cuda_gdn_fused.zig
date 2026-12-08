//! The GDN block's launches: fn_gdn_fused (front, chain, gated norm in one kernel a value head), the gated norm.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const Heads = @import("cuda_heads.zig").Heads;
const parts = @import("cuda_batch_state.zig");
const eps = @import("cuda_prompt_wt.zig").eps;

/// fn_gdn_fused for a pass that keeps a prompt-cache mark's state on the way (its chain stores it), unless
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_FUSED", true) catch true;
}

/// TF_FLASHNEXT_GDN_FUSED_DECODE=1: fn_gdn_fused below 64 rows and in shared rounds too (same bits); off: slower.
pub fn decodeOn() bool {
    return false;
}

/// Whether a shared round's lanes take fn_gdn_fused (TF_FLASHNEXT_GDN_FUSED_DECODE).
pub fn takes() bool {
    return on() and decodeOn();
}

/// fn_gdn_fused's inputs: projection rows, conv window and taps, gate parameters, the state and where it goes.
pub const In = struct { proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, state: u64, state_out: u64, norm: u64, heads: Heads, cuts: [2]Cut = .{ .{}, .{} } };

/// A prompt cache mark inside the pass: the state after `row` rows (1 .. rows) also into `state`; row 0: none.
pub const Cut = struct { row: u32 = 0, state: u64 = 0 };

/// fn_gdn_front, fn_gdn_chain_tpr and fn_gdn_norm over `rows` rows in one launch (their bits): out and xs.
pub fn launch(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, out: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(in.norm);
    a.add(eps);
    for ([_]u64{ out, xs, 0 }) |v| a.add(v); // no fp32 readouts kept
    // the marks run with whole heads only: a rank's half set (fn_gdn_fused_h8) takes none
    std.debug.assert(!in.heads.eql(.half) or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
    if (!in.heads.eql(.half)) for (in.cuts) |c| {
        a.add(@as(c_int, @intCast(c.row)));
        a.add(c.state);
    };
    try cuda.launch.launch(f, .{ .grid = .{ .x = in.heads.nv }, .block = .{ .x = parts.gdn_fused_threads }, .shared = parts.gdn_fused_smem }, stream, &a);
}

/// fn_gdn_norm over `rows` readouts ys: the gated norm into out, its sums into xs.
pub fn norm(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, heads: Heads) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv } }, stream, &b);
}

/// On by default: a decode or verify pass's DeltaNet conv-window step (fn_shift_window, a shared pass's
pub fn normShiftOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_NORM_SHIFT", true) catch true;
}

/// fn_gdn_norm over `rows` readouts, then the conv window `win` moved on past those rows of proj, its old rows into
pub fn normShift(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, win: u64, keep_proj: u64, keep_hist: u64) !void {
    if (proj % 16 != 0 or keep_proj % 16 != 0) return error.UnexpectedTensor;
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs, win, keep_proj, keep_hist }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = gdn.nv }, .block = .{ .x = gdn.dv } }, stream, &b);
}

/// A shared round's DeltaNet block via fn_gdn_fused per lane (a logged lane on the late front); false if nothing ran.
pub fn lanes(pass: anytype, lw: anytype, layer: usize, li: usize) !bool {
    if (!takes()) return false;
    const LayerKeep = parts.LayerKeep;
    const h = lw.heads;
    var any = false;
    for (pass.lanes) |l| {
        const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        if (lk.log == 0) any = true;
        // pending rows run whole heads only (--tp refuses them)
        if (lk.log != 0 and !h.eql(.full)) return error.UnexpectedTensor;
    }
    if (!any) return false;
    const late = @import("cuda_batch_late.zig");
    const g = try pass.k.gdnSet(h);
    const s = pass.s;
    const pw = h.projWidth();
    const vd = h.valueDim();
    const cd = h.convDim();
    var row0: usize = 0;
    for (pass.lanes) |l| {
        const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        const proj = s.proj + row0 * pw * 2;
        const qk = row0 * h.nk * gdn.dk * 4;
        const v = row0 * vd * 4;
        const out = s.gout + row0 * vd * 2;
        const xs = s.gxs + row0 * (vd / 32) * 4;
        try pass.copy(lk.proj, proj, l.rows * pw * 2);
        try pass.copy(lk.hist, l.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
        if (lk.log == 0) {
            const st = l.seq.state[li].ptr;
            const in: In = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (lk.state_out != 0) lk.state_out else st, .norm = lw.norm.ptr, .heads = h };
            try launch(g.fused, pass.stream, in, l.rows, out, xs);
        } else {
            try late.front(pass.k, pass.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
            try late.chain(pass.k, pass.stream, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v, li);
            try norm(g.norm, pass.stream, s.ys + v, proj, lw.norm.ptr, out, xs, l.rows, h);
        }
        // the lane's conv window moves on now: its block has read it
        try pass.shiftWindow(l.seq.conv[li].ptr, proj, pw, l.rows, gdn.taps - 1, cd);
        row0 += l.rows;
    }
    return true;
}
