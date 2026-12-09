//! A layer's writeback with its read-out's normalize in one launch, and the native read-out (TF_FLASHNEXT_HC_FUSE).
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const tiles = @import("cuda_tiles.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const pss_n = (dims / 256) * streams;

/// On by default (the same bits either way); TF_FLASHNEXT_HC_FUSE=0: the writeback and the normalize as two launches.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_HC_FUSE", true) catch true;
}

/// Whether hc_w's read-out takes its normed rows from the writeback (native down from 64 rows unless promptFused,
pub fn fuses(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) bool {
    const feed = @import("cuda_glue_feed.zig");
    const fitq_rows = n >= feed.rows_from and feed.rowsOn();
    const down = (hc_w.down.native != null and n >= 64 and !promptFused(pass, hc_w, n)) or (hc_w.down.fitq != null and fitq_rows);
    const ok_k = hc_w.down.k == wide or (hc_w.down.k == feed.feed_down_w8192.d and feed.rowsOn());
    return down and std.meta.eql(keep, parts.HcKeep{}) and ok_k and streams == 4 and pass.tri.writebackOwned() and pass.k.forms.hc_fuse;
}

/// Whether a prompt pass's rows take tiles.readoutFused: the setting, tiles.fused_rows or more, its BF16 shapes.
pub fn promptFused(pass: anytype, hc_w: wt.HcW, n: usize) bool {
    return pass.k.forms.readout_fused and pass.hooks.prompt and n >= tiles.fused_rows and tiles.nativeFused(hc_w);
}

/// The pending writeback with hc_w's normalize in one launch: the normed rows readoutNative reads, plus downFeed's.
pub fn writebackNorm(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const s = pass.s;
    const d = hc_w.down.k / streams;
    const dummy = s.dummy;
    const inj = s.inj + r0 * streams * 2;
    const rs = pass.rows * d;
    if (pass.pending == null) return wbn(pass, hc_w, r0, n, dummy, dummy, dummy, dummy, rs, 0, 1);
    pass.pending = null;
    if (pass.pending_f32) {
        pass.pending_f32 = false;
        return wbn(pass, hc_w, r0, n, s.moe_f32 + r0 * d * 4, inj, dummy, dummy, rs, 4, 1);
    }
    if (pass.pending_y_bf16) {
        pass.pending_y_bf16 = false;
        const sh = pass.pending_shared_bf16;
        const sh_f32 = pass.pending_shared_f32;
        pass.pending_shared_bf16 = 0;
        pass.pending_shared_f32 = false;
        const sh_ptr: u64 = if (sh != 0) sh + r0 * d * (if (sh_f32) @as(usize, 4) else @as(usize, 2)) else 0;
        return wbn(pass, hc_w, r0, n, sh_ptr, inj, s.y + r0 * s.slots * d * 2, s.wts + r0 * s.slots * 4, rs, if (sh_f32) @as(usize, 7) else @as(usize, 6), 1);
    }
    try wbn(pass, hc_w, r0, n, dummy, inj, s.y + r0 * s.slots * d * 4, s.wts + r0 * s.slots * 4, rs, 2, 1);
}

/// The writeback of a layer's mixer branch (`world` fp32 K slices `stride` apart) with the MLP read-out's normalize.
pub fn writebackNormSlices(pass: anytype, hc_w: wt.HcW, n: usize, stride: usize, world: usize) !void {
    const s = pass.s;
    return wbn(pass, hc_w, 0, n, s.part, s.inj, s.dummy, s.dummy, stride, 4, world);
}

/// The writeback of a layer's direct BF16 mixer branch (`branch` [n, dims] bf16) with the MLP read-out's normalize.
pub fn writebackNormBf16(pass: anytype, hc_w: wt.HcW, n: usize, branch: u64) !void {
    const s = pass.s;
    return wbn(pass, hc_w, 0, n, branch, s.inj, s.dummy, s.dummy, 0, 5, 1);
}

pub fn wbnTailOn() bool {
    const raw = std.c.getenv("TF_FLASHNEXT_HC_WBN_TAIL") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// hcWritebackNorm over rows [r0, r0 + n) in `mode`, carrying the FITQ down's producer when downFeed gives it.
fn wbn(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize, branch: u64, inj: u64, y: u64, wts: u64, rs: usize, mode: usize, world: usize) !void {
    const s = pass.s;
    const w_k = hc_w.down.k;
    const d = w_k / streams;
    const h = s.h + r0 * w_k * 2;
    const pss = s.pss + r0 * (w_k / 256) * 4;
    const norm = s.norm + r0 * w_k * 2;
    pass.wbn_tail_fed = false;
    const feed = if (r0 == 0) @import("cuda_fitq_pass.zig").downFeed(pass, hc_w) else null;
    if (feed) |f| {
        const gf = @import("cuda_glue_feed.zig");
        if (wbnTailOn() and d == 2048 and streams == 4 and n >= gf.rows_from and gf.rowsOn() and
            (mode == 0 or mode == 5 or mode == 6 or mode == 7))
        {
            if (hc_w.down.fitq) |fq_dn| {
                if (fq_dn.tail) |tw| {
                    if (tw.mode == .bf16 and tw.n == 4 and tw.k == 8192 and tw.scale == 1.0 and tw.codes != 0) {
                        if (pass.k.fitq) |kit| {
                            if (kit.tail != 0) {
                                try pass.tri.own.?.hcWritebackNormFeedTail(pass.stream, h, h, pss, branch, inj, y, wts, hc_w.scale.ptr, norm, tw.codes, kit.tail, eps, n, mode, s.slots - 1, s.slots, f);
                                pass.wbn_tail_fed = true;
                                return;
                            }
                        }
                    }
                }
            }
        }
        return pass.tri.own.?.hcWritebackNormFeed(pass.stream, h, h, pss, branch, inj, y, wts, hc_w.scale.ptr, norm, eps, rs, n, d, streams, mode, s.slots - 1, s.slots, world, f);
    }
    try pass.tri.hcWritebackNorm(h, h, pss, branch, inj, y, wts, hc_w.scale.ptr, norm, eps, rs, n, d, streams, mode, s.slots - 1, s.slots, world);
}

/// On by default: native down K slices go to fn_hc_reduce_act in reduce_kernel's order; TF_FLASHNEXT_HC_SLICES=0 not.
pub fn slicesOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: decode rows 1..16 of exact BF16 hyper-connection read-outs take the zero-spin fast kernels
pub fn bf16FastOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// Whether `hc_w` at decode rows [r0, r0 + n) can take the zero-spin fast BF16 read-out kernels.
pub fn bf16FastEligible(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize, keep: parts.HcKeep) bool {
    if (!bf16FastOn() or r0 != 0 or n == 0 or n > 16) return false;
    if (!std.meta.eql(keep, parts.HcKeep{})) return false;
    if (streams != 4) return false;
    const g = pass.tri.own orelse return false;
    if (!g.bf16_hc_fast) return false;
    if (pass.s.hc_bf16_cnt == 0 or 8 * n * hc_w.n_down * 4 > pass.s.hc_part_bytes) return false;
    const dn = hc_w.down.native orelse return false;
    const up = hc_w.up.native orelse return false;
    if (dn.mode != .bf16 or up.mode != .bf16 or dn.scale != 1.0 or up.scale != 1.0) return false;
    const supported = (dn.k == 10240 and up.k == 320) or (dn.k == 8192 and up.k == 256);
    if (!supported or dn.n != hc_w.n_down or up.n != dn.k) return false;
    const want_ndn = if (hc_w.has_inj == 1) up.k + streams else up.k;
    if (hc_w.n_down != want_ndn) return false;
    return @import("cuda").qmmf.slices(dn) == 8 and @import("cuda").qmmf.slices(up) == 1;
}

/// Fused writeback + RMSNorm for bf16FastEligible read-outs (wb_mode: 1 bf16, 2 fp32 slices, 3 pss-only, 4 MoE s.slots)
pub fn writebackNormBf16Fast(pass: anytype, hc_w: wt.HcW, n: usize, br: u64, inj: u64, y: u64, wts: u64, rs: usize, wb_mode: usize, world: usize) !void {
    const s = pass.s;
    const g = pass.tri.own.?;
    const dims_w = hc_w.down.native.?.k / streams;
    try g.hcBf16Wbn(pass.stream, s.h, s.h, s.pss, br, inj, y, wts, hc_w.scale.ptr, s.norm, rs, eps, n, wb_mode, s.slots - 1, s.slots, world, dims_w);
}

/// Fast zero-spin BF16 read-out over rows [0, n) whose normed rows are already in s.norm (same bits as readoutNative).
pub fn readoutBf16Fast(pass: anytype, hc_w: wt.HcW, n: usize) !void {
    const s = pass.s;
    const g = pass.tri.own.?;
    const dn = hc_w.down.native.?;
    const up = hc_w.up.native.?;
    const dims_w: usize = dn.k / streams;
    const low_w: usize = up.k;
    const inj_ptr = if (hc_w.has_inj == 1) s.inj else s.act;
    if (n <= 2) {
        try g.hcBf16Dn8Act(pass.stream, s.norm, dn.codes, s.act, s.xs_act, inj_ptr, s.hc_part, s.hc_bf16_cnt, n, hc_w.has_inj, low_w);
    } else {
        if (n <= 8) {
            try g.hcBf16Dn8(pass.stream, s.norm, dn.codes, s.hc_part, n, hc_w.has_inj, low_w);
        } else {
            try g.hcBf16Dn16(pass.stream, s.norm, dn.codes, s.hc_part, n, hc_w.has_inj, low_w);
        }
        try g.hcReduceAct(pass.stream, s.hc_part, s.act, s.xs_act, inj_ptr, 8, n, streams, low_w, hc_w.n_down, hc_w.has_inj);
    }
    if (n <= 4) {
        try g.hcBf16Up32Mix(pass.stream, s.act, up.codes, s.norm, s.hc_up, s.mixed, s.xsm, s.hc_bf16_cnt, n, dims_w);
    } else {
        if (n <= 8) {
            try g.hcBf16Up32(pass.stream, s.act, up.codes, s.hc_up, n, dims_w);
        } else {
            try pass.k.nativeMatmul(pass.stream, s.act, low_w, n, up, s.hc_up, s.native_part, .bf16);
        }
        try g.hcDenseMix(pass.stream, s.hc_up, s.norm, s.mixed, s.xsm, n, dims_w, streams);
    }
}

/// A read-out over rows [r0, r0 + n) whose normed rows are in: a FITQ down's via cuda_fitq_pass, a native one's here.
pub fn readoutNative(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const fitq = @import("cuda_fitq_pass.zig");
    if (hc_w.down.fitq != null) return fitq.readoutFed(pass, hc_w, r0, n, r0 == 0 and fitq.downFeed(pass, hc_w) != null);
    if (bf16FastEligible(pass, hc_w, r0, n, parts.HcKeep{})) return readoutBf16Fast(pass, hc_w, n);
    const s = pass.s;
    const inj = s.inj + r0 * streams * 2;
    const norm = s.norm + r0 * hc_w.down.k * 2;
    const act = s.act + r0 * hc_w.up.k * 2;
    const xs_act = s.xs_act + r0 * (hc_w.up.k / 32) * 4;
    const down = hc_w.down.native orelse return error.UnexpectedTensor;
    const up = hc_w.up.native orelse return error.UnexpectedTensor;
    if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor; // one slice within hc_part (hcPartRows)
    const sk: usize = if (slicesOn() and pass.tri.reduceActOwned()) try pass.k.nativeSlices(pass.stream, norm, hc_w.down.k, n, down, s.hc_part, s.native_part) else blk: {
        try pass.k.nativeMatmul(pass.stream, norm, hc_w.down.k, n, down, s.hc_part, s.native_part, .f32);
        break :blk 1;
    };
    const inj_ptr = if (hc_w.has_inj == 1) inj else act;
    try pass.tri.hcReduceAct(if (sk > 1) s.native_part else s.hc_part, act, xs_act, inj_ptr, sk, n, streams, hc_w.up.k, hc_w.n_down, hc_w.has_inj);
    try pass.k.nativeMatmul(pass.stream, act, hc_w.up.k, n, up, s.hc_up, s.native_part, .bf16);
    try pass.tri.hcDenseMix(s.hc_up, norm, s.mixed + r0 * (hc_w.down.k / streams) * 2, s.xsm + r0 * (hc_w.down.k / streams / 32) * 4, n, hc_w.down.k / streams, streams);
}

test "fused read-out: on takes the tiles from 768 rows and 0 keeps the five launches" {
    const cuda = @import("cuda");
    const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    const hc_w: wt.HcW = .{
        .scale = zero,
        .down = .{ .w = zero, .s = zero, .b = zero, .n = low, .k = wide, .native = cuda.modelopt.bf16Weight(0, low, wide) },
        .up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.modelopt.bf16Weight(0, wide, low) },
        .n_down = low,
        .has_inj = 0,
    };
    const Pass = struct {
        k: struct { forms: struct { readout_fused: bool } },
        hooks: struct { prompt: bool },
    };
    const enabled = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = true } };
    const disabled = Pass{ .k = .{ .forms = .{ .readout_fused = false } }, .hooks = .{ .prompt = true } };
    const decode = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = false } };
    try std.testing.expect(promptFused(enabled, hc_w, tiles.fused_rows));
    try std.testing.expect(promptFused(enabled, hc_w, 3072));
    try std.testing.expect(!promptFused(disabled, hc_w, 3072));
    try std.testing.expect(!promptFused(enabled, hc_w, tiles.fused_rows - 1));
    try std.testing.expect(!promptFused(decode, hc_w, 3072));
}

test "bf16FastEligible: admits Qwen4 (8192, 256) and Flash Next (10240, 320) decode shapes" {
    const cuda = @import("cuda");
    const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    const mk = struct {
        fn of(w_cols: usize, l_cols: usize) wt.HcW {
            return .{
                .scale = zero,
                .down = .{ .w = zero, .s = zero, .b = zero, .n = l_cols + 4, .k = w_cols, .native = cuda.modelopt.bf16Weight(0, l_cols + 4, w_cols) },
                .up = .{ .w = zero, .s = zero, .b = zero, .n = w_cols, .k = l_cols, .native = cuda.modelopt.bf16Weight(0, w_cols, l_cols) },
                .n_down = l_cols + 4,
                .has_inj = 1,
            };
        }
    }.of;
    const GlueStub = struct { bf16_hc_fast: bool = true };
    const g_stub = GlueStub{};
    const Pass = struct {
        tri: struct { own: ?*const GlueStub },
        s: struct { hc_bf16_cnt: u64 = 0x1000, hc_part_bytes: usize = 8 * 16 * 324 * 4 },
    };
    const p = Pass{ .tri = .{ .own = &g_stub }, .s = .{} };
    try std.testing.expect(bf16FastEligible(p, mk(10240, 320), 0, 1, parts.HcKeep{}));
    try std.testing.expect(bf16FastEligible(p, mk(8192, 256), 0, 1, parts.HcKeep{}));
    try std.testing.expect(bf16FastEligible(p, mk(8192, 256), 0, 16, parts.HcKeep{}));
    try std.testing.expect(!bf16FastEligible(p, mk(8192, 256), 0, 17, parts.HcKeep{}));
    try std.testing.expect(!bf16FastEligible(p, mk(8192, 192), 0, 1, parts.HcKeep{}));
}
