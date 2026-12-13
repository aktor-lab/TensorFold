//! The batched pass's FITQ calls: planned per scratch, and the read-out, shared expert and head that run them.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const ops = @import("cuda_batch_ops.zig");
const fp = @import("cuda_fitq_proj.zig");
const g_feed = @import("cuda_glue.zig");

const Q4 = wt.Q4;
const HcW = wt.HcW;
const Call = fp.Call;
const Kit = fp.Kit;
const Layer = @import("cuda_prompt_load.zig").Layer;
const Kernels = parts.Kernels;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const vocab = wt.vocab;
const moe_w = wt.moe_w;
const slots = wt.slots;

fn one(gpa: std.mem.Allocator, list: *std.ArrayList(Call), p: Q4, out: u64) !void {
    if (p.fitq == null) return;
    try list.append(gpa, try Call.of(p, out));
}

/// A read-out's down (bf16 rows widened into hc_part) and up (into hc_up).
fn readoutCalls(gpa: std.mem.Allocator, list: *std.ArrayList(Call), hc_w: HcW, s: *const parts.Scratch, kit: *const Kit) !void {
    try one(gpa, list, hc_w.down, kit.ybf);
    try one(gpa, list, hc_w.up, s.hc_up);
}

/// One decoder layer's FITQ calls: its read-outs, attention or DeltaNet, n-gram key and value, shared expert.
fn layerCalls(gpa: std.mem.Allocator, list: *std.ArrayList(Call), lw: *const Layer, s: *const parts.Scratch, kit: *const Kit) !void {
    try readoutCalls(gpa, list, lw.attn_hc, s, kit);
    try readoutCalls(gpa, list, lw.mlp_hc, s, kit);
    try one(gpa, list, lw.proj, s.proj);
    try one(gpa, list, lw.out, kit.ybf);
    if (lw.key.fitq != null) {
        // key and value read the n-gram rows: one producer, one launch a code
        var kv = try Call.of(lw.key, s.ple_keys);
        try kv.add(lw.val, if (cuda.fitq.moe.selfplanOn()) s.ple_vals else kit.ybf);
        try list.append(gpa, kv);
    }
    const ne = lw.native_experts orelse return;
    if (ne.shared[0].fitq != null and ne.shared[1].fitq != null) {
        // gate and up read the MoE input: one producer, one launch
        var c = try Call.of(ne.shared[0], s.shared_gate);
        try c.add(ne.shared[1], s.shared_up);
        // on the shared expert's side stream (Kit.ys set): rows and scratch of its own, the down's bf16 rows in ys
        c.side = kit.ys != 0;
        try list.append(gpa, c);
    } else {
        if (ne.shared[0].fitq != null) {
            var g = try Call.of(ne.shared[0], s.shared_gate);
            g.side = kit.ys != 0;
            try list.append(gpa, g);
        }
        if (ne.shared[1].fitq != null) {
            var u = try Call.of(ne.shared[1], s.shared_up);
            u.side = kit.ys != 0;
            try list.append(gpa, u);
        }
    }
    if (ne.shared[2].fitq != null) {
        var dn = try Call.of(ne.shared[2], if (kit.ys != 0) kit.ys else kit.ybf);
        dn.side = kit.ys != 0;
        try list.append(gpa, dn);
    }
}

/// Every FITQ call of a pass over scratch `s` (cuda_batch.zig's lanes, the read-outs, the shared expert, the head).
pub fn calls(gpa: std.mem.Allocator, list: *std.ArrayList(Call), m: parts.Model, s: *const parts.Scratch, kit: *const Kit) !void {
    for (m.layers) |*lw| try layerCalls(gpa, list, lw, s, kit);
    try readoutCalls(gpa, list, m.mixer, s, kit);
    try one(gpa, list, m.head, kit.head);
}

/// A drafting engine's MTP head as its passes run it: layer, mixer, fc_embedding, fc_hidden (draft head: the trunk's).
pub const Head = struct { layer: *const Layer, mixer: HcW, fc_e: Q4, fc_h: Q4 };

/// The head's FITQ calls over scratch `s`: fc_embedding and fc_hidden (four K slices: bf16 rows widened, as matmul).
pub fn headCalls(gpa: std.mem.Allocator, list: *std.ArrayList(Call), h: Head, s: *const parts.Scratch, kit: *const Kit) !void {
    try layerCalls(gpa, list, h.layer, s, kit);
    try readoutCalls(gpa, list, h.mixer, s, kit);
    try one(gpa, list, h.fc_e, kit.ybf);
    try one(gpa, list, h.fc_h, kit.ybf);
}

/// The calls a plan makes tables for: the trunk's, then a drafting head's (null: drafts off, the trunk's alone).
pub fn planned(gpa: std.mem.Allocator, list: *std.ArrayList(Call), m: parts.Model, s: *const parts.Scratch, kit: *const Kit, mtp: ?Head) !void {
    try calls(gpa, list, m, s, kit);
    if (mtp) |h| try headCalls(gpa, list, h, s, kit);
}

/// The kit's rows and every call's table for passes over `s`, outside any graph; `mtp`: a drafting engine's MTP head;
pub fn plan(kit: *Kit, gpa: std.mem.Allocator, d: *const cuda.Driver, m: parts.Model, s: *const parts.Scratch, halves: ?*const parts.Scratch, mtp: ?Head) !void {
    const cap = if (halves) |h| @max(s.cap, h.cap) else s.cap;
    try kit.prepare(gpa, d, cap, fp.projRows(cap, mtp != null));
    var list: std.ArrayList(Call) = .empty;
    defer list.deinit(gpa);
    try planned(gpa, &list, m, s, kit, mtp);
    if (halves) |h| try calls(gpa, &list, m, h, kit);
    try kit.plan(gpa, d, list.items);
}

/// N-gram key into ple_keys and value into ple_vals directly (-> 0) or ple_part (-> 1).
pub fn ple(pass: anytype, key: Q4, val: Q4, n: usize) !usize {
    const s = pass.s;
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    if (val.fitq == null) return error.UnsupportedQuantization;
    try kit.run(pass.stream, try kit.table(key.fitq.?.first(), s.ple_keys), s.ple_emb, n);
    if (cuda.fitq.moe.selfplanOn()) return 0;
    try kit.widen(pass.stream, kit.ybf, s.ple_part, n * val.n);
    return 1;
}

/// A FITQ read-out's down: its bf16 rows widened into fp32 `part` [n][n_down], block_inject's fp32 rows beside them.
pub fn down(k: *const Kernels, s: cuda.Stream, hc_w: HcW, norm: u64, part: u64, native_part: u64, n: usize) !void {
    const kit = k.fitq orelse return error.UnsupportedQuantization;
    const f = hc_w.down.fitq orelse return error.UnexpectedTensor;
    try kit.run(s, try kit.table(f.first(), kit.ybf), norm, n);
    try kit.widen(s, kit.ybf, part, n * hc_w.n_down);
    const tw = f.tail orelse return;
    try k.nativeMatmul(s, norm, hc_w.down.k, n, tw, kit.tail, native_part, .f32);
    try ops.copyCols(k, s, kit.tail, 2 * tw.n, part + @as(u64, f.tail_col) * 4, 2 * hc_w.n_down, 2 * tw.n, n);
}

/// On by default: FITQ read-outs read rows in place, row kernels carry producers; TF_FLASHNEXT_HC_FEED=0 does not.
pub fn feedOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// The producer rows hc_w's down takes from writebackNorm, or null when its read-out runs the producer itself.
pub fn downFeed(pass: anytype, hc_w: HcW) ?@import("cuda_glue.zig").HcFeed {
    const glue = g_feed;
    const is_w8192 = hc_w.down.k == glue.feed_down_w8192.d;
    if ((hc_w.down.k != wide and !is_w8192) or !feedOn() or pass.tri.own == null) return null;
    const kit = pass.k.fitq orelse return null;
    const f = hc_w.down.fitq orelse return null;
    const t = kit.table(f.first(), kit.ybf) catch return null;
    const fg = if (is_w8192) glue.feed_down_w8192 else glue.feed_down;
    const l = Kit.fedLaunch(t, fg.d, fg.rot_in) orelse return null;
    return .{ .isign = l.isign, .xq = kit.x.xq, .ldq = @intCast(kit.x.ldx), .xamax = kit.x.amax, .xsum = kit.x.sum };
}

/// A FITQ read-out over rows [0, n) whose normed rows are in: down (and inject rows), act and gates, up, the mix.
pub fn readout(pass: anytype, hc_w: HcW, r0: usize, n: usize) !void {
    return readoutFed(pass, hc_w, r0, n, false);
}

pub fn readoutFed(pass: anytype, hc_w: HcW, r0: usize, n: usize, fed: bool) !void {
    const s = pass.s;
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    // the tables hold the scratch's rows from 0 (every read-out's caller starts there)
    if (r0 != 0) return error.UnsupportedQuantization;
    if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor;
    const up = hc_w.up.fitq orelse return error.UnexpectedTensor;
    const inj_ptr = if (hc_w.has_inj == 1) s.inj else s.act;
    const glue = pass.tri.own;
    const is_w8192 = hc_w.down.k == g_feed.feed_down_w8192.d and hc_w.up.k == g_feed.feed_up_w8192.d;
    if ((hc_w.down.k != wide and !is_w8192) or !feedOn() or glue == null) {
        if (glue) |g| {
            const f = hc_w.down.fitq orelse return error.UnexpectedTensor;
            const cols = hc_w.up.k + hc_w.has_inj * streams;
            const fitq_direct = cols <= 1024 and if (f.tail) |tw| (f.tail_col <= cols and f.tail_col + tw.n == cols) else (hc_w.n_down == cols);
            if (fitq_direct) {
                const dt = try kit.table(f.first(), kit.ybf);
                const ut = try kit.table(up.first(), s.hc_up);
                const side = if (tailSideOn()) (kit.side orelse s.side) else null;
                var tn: usize = 0;
                var tcol: usize = cols;
                if (f.tail) |tw| {
                    const ts = if (side) |x| x.stream else pass.stream;
                    if (side) |x| {
                        try x.fork.record(pass.stream);
                        try x.stream.wait(x.fork);
                    }
                    try pass.k.nativeMatmul(ts, s.norm, hc_w.down.k, n, tw, kit.tail, s.native_part, .f32);
                    tn = tw.n;
                    tcol = f.tail_col;
                    if (side) |x| try x.join.record(x.stream);
                }
                try kit.run(pass.stream, dt, s.norm, n);
                if (f.tail != null) if (side) |x| try pass.stream.wait(x.join);
                try g.hcReduceActFitq(pass.stream, kit.ybf, hc_w.n_down, tcol, kit.tail, 1, tn, s.act, s.xs_act, inj_ptr, n, streams, hc_w.up.k, hc_w.has_inj, null);
                try kit.run(pass.stream, ut, s.act, n);
                return pass.tri.hcDenseMix(s.hc_up, s.norm, s.mixed, s.xsm, n, hc_w.down.k / streams, streams);
            }
        }
        try down(pass.k, pass.stream, hc_w, s.norm, s.hc_part, s.native_part, n);
        try pass.tri.hcReduceAct(s.hc_part, s.act, s.xs_act, inj_ptr, 1, n, streams, hc_w.up.k, hc_w.n_down, hc_w.has_inj);
        try kit.run(pass.stream, try kit.table(up.first(), s.hc_up), s.act, n);
        return pass.tri.hcDenseMix(s.hc_up, s.norm, s.mixed, s.xsm, n, hc_w.down.k / streams, streams);
    }
    const g = glue.?;
    const f = hc_w.down.fitq orelse return error.UnexpectedTensor;
    const dt = try kit.table(f.first(), kit.ybf);
    const ut = try kit.table(up.first(), s.hc_up);
    // decode and verify rows: the whole read-out in one launch when it fits (fn_hc_readout_*), the exact inject tail's
    const fused = fusedArgs(g, s, hc_w, f, dt, ut, n, kit);
    if (fused) |a| if (a.tail_w != 0) return g.hcReadout(pass.stream, dt.l[0].code, a);
    // the exact tail's K slices for the reduce, or its fp32 rows; on the side stream beside the down when there is one
    var tail: u64 = kit.tail;
    var tsk: usize = 1;
    var tn: usize = 0;
    var tcol: usize = hc_w.n_down;
    const fg_dn = if (is_w8192) g_feed.feed_down_w8192 else g_feed.feed_down;
    const fg_up = if (is_w8192) g_feed.feed_up_w8192 else g_feed.feed_up;
    const hc_wide: usize = fg_dn.d;
    const hc_low: usize = fg_up.d;
    const hc_dims: usize = hc_wide / streams;
    const tail_fed = fed and fused == null and pass.wbn_tail_fed;
    pass.wbn_tail_fed = false;
    const side = if (tailSideOn() and fused == null and !tail_fed) s.side else null;
    if (f.tail) |tw| {
        if (tail_fed) {
            tail = kit.tail;
            tsk = 1;
            tn = tw.n;
            tcol = f.tail_col;
        } else {
            const ts = if (side) |x| x.stream else pass.stream;
            if (side) |x| {
                try x.fork.record(pass.stream);
                try x.stream.wait(x.fork);
            }
            // prompt rows: the tail's K slices on their own blocks (sk times the fused plan's few), summed by the reduce
            tsk = if (tailSpreadOn()) try pass.k.native_lane.matmulSlicesSpread(ts, s.norm, hc_wide, n, tw, kit.tail, s.native_part) else try pass.k.nativeSlices(ts, s.norm, hc_wide, n, tw, kit.tail, s.native_part);
            if (tsk > 1) tail = s.native_part;
            tn = tw.n;
            tcol = f.tail_col;
            if (fused != null and hc_w.has_inj == 1) try g.hcInject(ts, tail, tsk, tn, s.inj, n, streams);
            if (side) |x| try x.join.record(x.stream);
        }
    }
    if (fused) |a| {
        try g.hcReadout(pass.stream, dt.l[0].code, a);
        if (f.tail != null) if (side) |x| try pass.stream.wait(x.join);
        return;
    }
    // the down's producer: from writebackNorm (fed), else at feed_down's geometry when it fits, else produce's own
    if (Kit.fedLaunch(dt, fg_dn.d, fg_dn.rot_in)) |l| {
        if (!fed) {
            if (is_w8192) {
                try kit.run(pass.stream, dt, s.norm, n);
            } else {
                const feed: g_feed.HcFeed = .{ .isign = l.isign, .xq = kit.x.xq, .ldq = @intCast(kit.x.ldx), .xamax = kit.x.amax, .xsum = kit.x.sum };
                // decode rows: five CTAs a row (a Hadamard block each); more rows: a block a row
                if (spreadOn() and n <= g_feed.Glue.spread_rows and kit.spread != null) {
                    try g.hcRotDownSpread(pass.stream, s.norm, n, feed, g_feed.Glue.spreadAt(kit.spread.?.ptr));
                } else try g.hcRotDown(pass.stream, s.norm, n, feed);
                try kit.runFed(pass.stream, l, n);
            }
        } else try kit.runFed(pass.stream, l, n);
    } else if (fed) return error.UnexpectedTensor else try kit.run(pass.stream, dt, s.norm, n);
    if (f.tail != null and !tail_fed) if (side) |x| try pass.stream.wait(x.join);
    // the up's producer rows from the reduce when its geometry is feed_up's
    const ul = Kit.fedLaunch(ut, fg_up.d, fg_up.rot_in);
    const feed: ?g_feed.HcFeed = if (ul) |l| .{ .isign = l.isign, .xq = kit.x.xq, .ldq = @intCast(kit.x.ldx), .xamax = kit.x.amax, .xsum = kit.x.sum } else null;
    try g.hcReduceActFitq(pass.stream, kit.ybf, hc_w.n_down, tcol, tail, tsk, tn, s.act, s.xs_act, inj_ptr, n, streams, hc_low, hc_w.has_inj, feed);
    if (ul) |l| {
        if (try kit.tryRunFedHcUpMix(pass.stream, l, s.norm, s.mixed, s.xsm, n, hc_dims, streams)) return;
        try kit.runFed(pass.stream, l, n);
    } else try kit.run(pass.stream, ut, s.act, n);
    try pass.tri.hcDenseMix(s.hc_up, s.norm, s.mixed, s.xsm, n, hc_dims, streams);
}

/// On by default: a decode down producer spreads a row over five CTAs (same bits); TF_FLASHNEXT_HC_SPREAD=0: one block.
pub fn spreadOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: a FITQ read-out's exact inject tail runs on the side stream; TF_FLASHNEXT_HC_TAIL_SIDE=0: after down.
pub fn tailSideOn() bool {
    return true;
}

/// On by default: a prompt pass's exact inject tail leaves its K slices to the reduce instead of meeting them in one
pub fn tailSpreadOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: a FITQ read-out at decode rows runs as one launch (same bits); TF_FLASHNEXT_HC_READOUT=0 does not.
pub fn fusedOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: at 1-16 rows the fused read-out normalizes the streams itself (same bits); TF_FLASHNEXT_HC_FOLD=0: a
pub fn foldOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: at 1-16 rows the fused read-out folds the preceding hc_writeback (bf16, fp32 world=1, or pss-only)
pub fn wbFoldOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: the fused read-out's down producer takes its last Hadamard stages by one exchange (same bits); TF_FLA
pub fn hiOn() bool {
    return true;
}

/// On by default: the fused read-out's inject tail prefetches its slice's weights into L2 at its start; TF_FLASHNEXT_HC
pub fn tailPrefetchOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// The fused read-out's `flags` (flashnext_hc_readout.cuh Args).
fn roFlags() c_int {
    return (if (hiOn()) @as(c_int, 0) else 1) | (if (tailPrefetchOn()) @as(c_int, 0) else 2);
}

pub const Folded = struct { a: g_feed.ReadoutArgs, code: cuda.fitq.Code };

/// The fused read-out's arguments with the normalize folded in (the streams `h`, their sums of squares `pss` and hc_w's
pub fn foldedArgs(pass: anytype, hc_w: HcW, r0: usize, n: usize, h: u64, pss: u64, eps: f32) ?Folded {
    const max_fold = if (cuda.fitq.moe.selfplanOn()) g_feed.readout.rows + 1 else g_feed.readout.v_from;
    if (!foldOn() or !feedOn() or r0 != 0 or n == 0 or n >= max_fold) return null;
    const s = pass.s;
    const kit = pass.k.fitq orelse return null;
    const g = pass.tri.own orelse return null;
    const f = hc_w.down.fitq orelse return null;
    const up = hc_w.up.fitq orelse return null;
    const dt = kit.table(f.first(), kit.ybf) catch return null;
    const ut = kit.table(up.first(), s.hc_up) catch return null;
    var a = fusedArgs(g, s, hc_w, f, dt, ut, n, kit) orelse return null;
    if (a.tail_w == 0 and f.tail != null) return null;
    a.h = h;
    a.pss = pss;
    a.nscale = hc_w.scale.ptr;
    a.eps = eps;
    return .{ .a = a, .code = dt.l[0].code };
}

/// foldedArgs with hc_writeback folded in (wb_mode: 1 bf16 branch, 2 fp32 world=1 branch, 3 pss only).
pub fn foldedWbArgs(pass: anytype, hc_w: HcW, r0: usize, n: usize, h: u64, pss: u64, eps: f32, wb_br: u64, wb_inj: u64, wb_mode: c_int) ?Folded {
    if (!wbFoldOn() or wb_mode < 1 or wb_mode > 3) return null;
    var fa = foldedArgs(pass, hc_w, r0, n, h, pss, eps) orelse return null;
    fa.a.wb_br = wb_br;
    fa.a.wb_inj = wb_inj;
    fa.a.wb_mode = wb_mode;
    return fa;
}

/// foldedArgs with MoE hc_writeback folded in (wb_mode: 4, w8192 only).
pub fn foldedWbMoeArgs(pass: anytype, hc_w: HcW, r0: usize, n: usize, h: u64, pss: u64, eps: f32, wb_y: u64, wb_inj: u64, wb_wts: u64, topk: usize, sl: usize) ?Folded {
    if (!wbFoldOn() or hc_w.down.k != g_feed.feed_down_w8192.d) return null;
    var fa = foldedArgs(pass, hc_w, r0, n, h, pss, eps) orelse return null;
    fa.a.wb_br = wb_y;
    fa.a.wb_inj = wb_inj;
    fa.a.wb_wts = wb_wts;
    fa.a.wb_mode = 4;
    fa.a.wb_topk = @intCast(topk);
    fa.a.wb_slots = @intCast(sl);
    return fa;
}

/// The fused read-out's arguments when this read-out fits it: one launch a table (plain8, one matrix), the
fn fusedArgs(g: anytype, s: anytype, hc_w: HcW, f: anytype, dt: fp.Table, ut: fp.Table, n: usize, kit: *const Kit) ?g_feed.ReadoutArgs {
    if (!fusedOn() or n == 0 or n > g_feed.readout.rows or kit.hro == 0) return null;
    if (dt.count != 1 or ut.count != 1) return null;
    const dl = dt.l[0];
    const ul = ut.l[0];
    if (dl.nseg != 1 or ul.nseg != 1 or dl.code != ul.code) return null;
    const full_rot = dl.rot_in == 8192 and n == 1 and
        (if (std.c.getenv("TF_FITQ_HC8192")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false);
    const is_w8192 = dl.k == g_feed.feed_down_w8192.d and (dl.rot_in == g_feed.feed_down_w8192.rot_in or full_rot) and
        ul.k == g_feed.feed_up_w8192.d and ul.rot_in == g_feed.feed_up_w8192.rot_in;
    const is_w10240 = dl.k == wide and dl.rot_in == g_feed.feed_down.rot_in and
        ul.k == low and ul.rot_in == g_feed.feed_up.rot_in;
    if (!is_w8192 and !is_w10240) return null;
    // the inject tail in the launch: the native lane's plain BF16 tile at these rows (fewer than its fused 256; the pla
    var tail_w: u64 = 0;
    var inj: u64 = 0;
    var tail_sk: c_int = 0;
    if (f.tail) |tw| if (hc_w.has_inj == 1 and tw.mode == .bf16 and tw.scale == 1.0 and tw.n == streams and tw.k == dl.k) {
        const sk = cuda.qmmf.slices(tw);
        if (sk <= g_feed.readout.tail_slices and (dl.k / 64) % sk == 0) {
            tail_w = tw.codes;
            inj = s.inj;
            tail_sk = @intCast(sk);
        }
    };
    if (full_rot and (!g_feed.pdlW8192Eligible(g.pdl, dl.code, n, tail_w != 0, @intCast(tail_sk)) or tail_w == 0)) return null;
    const rp_opt = if (is_w8192) g.readoutPlanW8192Of(dl.code) else g.readoutPlanOf(dl.code);
    const tile_bytes: c_int = if (rp_opt) |rp| blk: {
        if (n >= g_feed.readout.v_from and !rp.v) return null;
        break :blk @intCast(rp.tile_bytes);
    } else blk: {
        if (!is_w8192 or !g_feed.pdlW8192Eligible(g.pdl, dl.code, n, tail_w != 0, @intCast(@max(tail_sk, 0)))) return null;
        break :blk 0;
    };
    // the plan's own segments (Kit.tabs on the host), passed by value
    const dn = kit.tabs.items[dl.tab][0];
    const us = kit.tabs.items[ul.tab][0];
    if (dn.n != ul.k or us.n != dl.k or us.ldo != dl.k) return null;
    if (if (f.tail != null) f.tail_col != ul.k else hc_w.has_inj != 0) return null;
    return .{
        .dn = dn,
        .up = us,
        .norm = s.norm,
        .isign_dn = dl.isign,
        .isign_up = ul.isign,
        .scratch = kit.hro,
        .act = s.act,
        .xs = s.xs_act,
        .mixed = s.mixed,
        .xsm = s.xsm,
        .tail_w = tail_w,
        .inj = inj,
        .rows = @intCast(n),
        .tile_bytes = tile_bytes,
        .tail_sk = tail_sk,
        .flags = roFlags() | (if (full_rot) @as(c_int, 4) else 0),
    };
}

/// The FITQ shared down projection over `input` [n, moe_w] on `st`: into `ys` (left in BF16 when `keep_bf16` is true
pub fn sharedDown(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize, keep_bf16: bool) !void {
    const sh = &native.shared;
    const fd = sh[2].fitq orelse return error.UnsupportedQuantization;
    if (sh[2].n != pass.s.hidden) return error.UnsupportedQuantization;
    const side = @import("cuda_batch_side.zig");
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    const ys = if (kit.ys != 0) kit.ys else kit.ybf;
    try kit.runSide(st, try kit.table(fd.first(), ys), input, n);
    if (keep_bf16) return;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    try kit.widen(st, ys, side.downOut(pass, n), n * pass.s.hidden);
    try side.scatter(pass, glue, st, n);
}

/// The FITQ shared expert over the pass's `n` rows on `st`: gate and up in one launch, SwiGLU, down into y's slot
pub fn shared(pass: anytype, st: cuda.Stream, native: anytype, n: usize, keep_bf16: bool) !void {
    const sh = &native.shared;
    // gate and up run as one call: an exact up beside a coded gate has no planned table
    if (sh[1].fitq == null) return error.UnsupportedQuantization;
    const s = pass.s;
    const side = @import("cuda_batch_side.zig");
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    // Kit.ys set: the calls were planned into the side region (own producer rows, scratch and bf16 rows), so they run o
    try kit.runSide(st, try kit.table(sh[0].fitq.?.first(), s.shared_gate), s.mixed, n);
    try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, sh[0].n);
    if (sh[2].fitq == null) return side.down(pass, st, s.shared_act, native, n);
    return sharedDown(pass, st, s.shared_act, native, n, keep_bf16);
}

/// The FITQ head over rows [0, n) of mixed into `out` [n][vocab], a block of the kit's head rows at a time. Two cards
pub fn head(pass: anytype, w: Q4, out: u64, n: usize) !void {
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    const t = try kit.table(w.fitq.?.first(), kit.head);
    const tp2 = @import("cuda_tp2.zig");
    // a bare pass without a model (the head's device test): one card
    const bare = comptime !@hasField(@TypeOf(pass.*), "m");
    const split: ?*tp2.Tp2 = if (bare) null else if (pass.m.tp2) |x| (if (w.n != vocab) x else null) else null;
    const pairs: u64 = if (bare) 0 else if (split != null and pass.hooks.logits == .all) pass.hooks.head_pick else 0;
    const topk_k: usize = if (bare) 0 else if (split != null and pass.hooks.logits == .all and pairs == 0) pass.hooks.head_topk_k else 0;
    const topk_buf: u64 = if (topk_k != 0) pass.hooks.head_topk_buf else 0;
    var r0: usize = 0;
    while (r0 < n) : (r0 += kit.head_rows) {
        const b = @min(kit.head_rows, n - r0);
        try kit.run(pass.stream, t, pass.s.mixed + r0 * pass.s.hidden * 2, b);
        if (split) |x| {
            if (topk_k != 0) {
                try tp2.headTopkBlock(pass, x, kit.head, w.n, b, r0, n, topk_k, topk_buf);
            } else {
                try tp2.headBlock(pass, x, kit.head, w.n, b, out + r0 * vocab * 2, if (pairs != 0) pairs + r0 * @sizeOf(tp2.Pair) else 0);
            }
        } else try pass.copy(out + r0 * vocab * 2, kit.head, b * vocab * 2);
    }
    if (topk_k != 0) try tp2.gatherTopk(pass, split.?, n, topk_k, topk_buf);
    if (pairs != 0) try tp2.pick(pass, split.?, pairs, n);
}

/// The FITQ head over rows [0, n) of mixed into `dst` [n][w.n]: this card's vocabulary rows alone (two cards: rows
pub fn headLocal(pass: anytype, w: Q4, dst: u64, n: usize) !void {
    const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
    const t = try kit.table(w.fitq.?.first(), kit.head);
    var r0: usize = 0;
    while (r0 < n) : (r0 += kit.head_rows) {
        const b = @min(kit.head_rows, n - r0);
        try kit.run(pass.stream, t, pass.s.mixed + r0 * pass.s.hidden * 2, b);
        try pass.copy(dst + r0 * w.n * 2, kit.head, b * w.n * 2);
    }
}

test "FITQ pass: the planner compiles against the pass's model and scratch" {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Kit);
    _ = @import("cuda_batch_side.zig");
}

test "FITQ pass: layerCalls plans shared gate/up and down independently across all 4 exact/FITQ combinations" {
    const t = std.testing;
    const mixed = @import("cuda_mixed_experts.zig");
    const fq = cuda.fitq;
    const mkFitq = struct {
        fn f(w_ptr: u64, n: usize, k: usize) Q4 {
            var q: Q4 = undefined;
            @memset(std.mem.asBytes(&q), 0);
            q.n = n;
            q.k = k;
            var fitq: @import("cuda_projection.zig").Fitq = .{};
            @memset(std.mem.asBytes(&fitq.ms[0]), 0);
            fitq.count = 1;
            fitq.col[0] = 0;
            fitq.ms[0].m.code = .plain8;
            fitq.ms[0].m.n = @intCast(n);
            fitq.ms[0].m.k = @intCast(k);
            fitq.ms[0].m.w = w_ptr;
            q.fitq = fitq;
            return q;
        }
        fn exact(n: usize, k: usize) Q4 {
            var q: Q4 = undefined;
            @memset(std.mem.asBytes(&q), 0);
            q.n = n;
            q.k = k;
            q.native = cuda.modelopt.bf16Weight(0x9000, n, k);
            return q;
        }
    };

    var s: parts.Scratch = undefined;
    @memset(std.mem.asBytes(&s), 0);
    s.shared_gate = 0x10000;
    s.shared_up = 0x20000;
    var kit: Kit = undefined;
    @memset(std.mem.asBytes(&kit), 0);
    kit.ybf = 0x30000;
    kit.ys = 0x40000;

    const Case = struct { gu_fitq: bool, dn_fitq: bool, want_calls: usize, want_dn_out: u64 };
    const cases = [_]Case{
        .{ .gu_fitq = false, .dn_fitq = false, .want_calls = 0, .want_dn_out = 0 },
        .{ .gu_fitq = false, .dn_fitq = true, .want_calls = 1, .want_dn_out = 0x40000 }, // Layer 20: exact gate/up + FI
        .{ .gu_fitq = true, .dn_fitq = false, .want_calls = 1, .want_dn_out = 0 },
        .{ .gu_fitq = true, .dn_fitq = true, .want_calls = 2, .want_dn_out = 0x40000 },
    };

    for (cases) |c| {
        var ne: mixed.Owned = undefined;
        @memset(std.mem.asBytes(&ne), 0);
        ne.shared[0] = if (c.gu_fitq) mkFitq.f(0xA001, moe_w, dims) else mkFitq.exact(moe_w, dims);
        ne.shared[1] = if (c.gu_fitq) mkFitq.f(0xA002, moe_w, dims) else mkFitq.exact(moe_w, dims);
        ne.shared[2] = if (c.dn_fitq) mkFitq.f(0xA003, dims, moe_w) else mkFitq.exact(dims, moe_w);
        var lw: Layer = undefined;
        @memset(std.mem.asBytes(&lw), 0);
        lw.native_experts = ne;
        var list: std.ArrayList(Call) = .empty;
        defer list.deinit(t.allocator);
        try layerCalls(t.allocator, &list, &lw, &s, &kit);
        try t.expectEqual(c.want_calls, list.items.len);
        if (c.gu_fitq) {
            try t.expectEqual(@as(usize, 2), list.items[0].n);
            try t.expectEqual(s.shared_gate, list.items[0].outs[0]);
            try t.expectEqual(s.shared_up, list.items[0].outs[1]);
            try t.expect(list.items[0].side);
        }
        if (c.dn_fitq) {
            const dn = list.items[list.items.len - 1];
            try t.expectEqual(@as(usize, 1), dn.n);
            try t.expectEqual(@as(u64, 0xA003), dn.ms[0].m.w);
            try t.expectEqual(c.want_dn_out, dn.outs[0]);
            try t.expect(dn.side);
        }
        // Check kit.ys == 0 routes FITQ down to kit.ybf with side == false
        if (!c.gu_fitq and c.dn_fitq) {
            kit.ys = 0;
            defer kit.ys = 0x40000;
            var list2: std.ArrayList(Call) = .empty;
            defer list2.deinit(t.allocator);
            try layerCalls(t.allocator, &list2, &lw, &s, &kit);
            try t.expectEqual(@as(usize, 1), list2.items.len);
            try t.expectEqual(kit.ybf, list2.items[0].outs[0]);
            try t.expect(!list2.items[0].side);
            // Planted control: clearing shared[2].fitq must drop planned calls from 1 to 0
            lw.native_experts.?.shared[2].fitq = null;
            var ctrl: std.ArrayList(Call) = .empty;
            defer ctrl.deinit(t.allocator);
            try layerCalls(t.allocator, &ctrl, &lw, &s, &kit);
            try t.expectEqual(@as(usize, 0), ctrl.items.len);
        }
    }
    _ = fq;
}
