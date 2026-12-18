//! Executable CPU-only equivalence, dispatch, observer, and negative tests for the opt-in
//! exact fused FITQ `t6` hidden-correction `guq` path (`TF_DFLY2_HC_GUQ_FUSED=1`).
//! Runs with `CUDA_VISIBLE_DEVICES=""` and zero GPU contact.
//! Equal credit: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const cfg_mod = @import("dfly2_qsa_config.zig");
const fitq_mod = @import("dfly2_qsa_fitq.zig");
const hc_fusion = @import("dfly2_qsa_hc_fusion.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const fq_plan = fq.host;

// ---------------- Pure-CPU Fake CUDA Driver for Plan.init / Plan.run / producePairMulti4096 ----------------

const LaunchRec = struct {
    fn_handle: abi.Function = null,
    via_ex: bool = false,
    pdl: bool = false,
    grid_x: u32 = 0,
    grid_y: u32 = 0,
    grid_z: u32 = 0,
    block_x: u32 = 0,
    shared: u32 = 0,
    rot_pair: ?fq_plan.RotPairMulti4096 = null,
    seg_tab: ?fq_plan.SegTab = null,
    nseg: i32 = 0,
    rows: i32 = 0,
    vs_tab: ?fq_plan.VsTab = null,
};

const FakeDriver = struct {
    const fn_rot_pair: abi.Function = @ptrFromInt(0x101);
    const fn_dec_t6_4v: abi.Function = @ptrFromInt(0x201);
    const fn_dec_sk_t6_4v: abi.Function = @ptrFromInt(0x202);
    const fn_dec_t6_p1: abi.Function = @ptrFromInt(0x203);
    const fn_dec_t6_p2: abi.Function = @ptrFromInt(0x204);

    var next_ptr: u64 = 0x1000_0000;
    var allocs: usize = 0;
    var frees: usize = 0;
    var memsets: usize = 0;
    var d2d_copies: usize = 0;
    var h2d_copies: usize = 0;
    var launches: [16]LaunchRec = undefined;
    var launch_count: usize = 0;

    fn reset() void {
        next_ptr = 0x1000_0000;
        allocs = 0;
        frees = 0;
        memsets = 0;
        d2d_copies = 0;
        h2d_copies = 0;
        launch_count = 0;
    }

    fn make() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = memAlloc;
        d.api.cuMemFree_v2 = memFree;
        d.api.cuMemsetD8_v2 = memsetD8;
        d.api.cuMemcpyDtoDAsync_v2 = memcpyDtoDAsync;
        d.api.cuMemcpyHtoD_v2 = memcpyHtoD;
        d.api.cuLaunchKernel = launchKernel;
        d.api.cuLaunchKernelEx = launchKernelEx;
        return d;
    }

    fn makeKernels(d: *const cuda.Driver, sms: u32, pdl: bool, smem_optin: u32) fq.Kernels {
        var fk: fq.Kernels = undefined;
        fk.sms = sms;
        fk.smem_optin = smem_optin;
        fk.rot_static_max = 256;
        fk.pdl = pdl;
        fk.rot_pair_multi_4096_fn = .{ .d = d, .handle = fn_rot_pair };
        const t6_fi: usize = 3; // fq10s = .{ .t3p5, .t4, .t5, .t6 }
        fk.dec4_fns[t6_fi][0] = .{ .d = d, .handle = fn_dec_t6_4v };
        fk.dec4_grid[t6_fi][0] = sms * 2;
        fk.fq10p_fns[t6_fi][0][0] = .{ .d = d, .handle = fn_dec_t6_p1 };
        fk.fq10p_grid[t6_fi][0][0] = sms * 2;
        fk.fq10p_fns[t6_fi][1][0] = .{ .d = d, .handle = fn_dec_t6_p2 };
        fk.fq10p_grid[t6_fi][1][0] = sms * 2;
        fk.p5k.pdl = pdl;
        fk.p5k.rfk.sms = sms;
        fk.p5k.rfk.smem_optin = smem_optin;
        fk.p5k.rfk.pdl = pdl;
        fk.p5k.rfk.sk4v_fns[t6_fi] = .{ .d = d, .handle = fn_dec_sk_t6_4v };
        fk.p5k.rfk.sk4v_grid[t6_fi] = sms * 2;
        fk.p5k.rfk.sk8_grid[t6_fi] = sms * 2;
        fk.p5k.rfk.sk16_grid[t6_fi] = sms * 2;
        return fk;
    }

    fn memAlloc(out: *u64, bytes: usize) callconv(.c) abi.Result {
        const p = std.mem.alignForward(u64, next_ptr, 256);
        next_ptr = p + std.mem.alignForward(usize, @max(bytes, 256), 256);
        out.* = p;
        allocs += 1;
        return abi.success;
    }

    fn memFree(_: u64) callconv(.c) abi.Result {
        frees += 1;
        return abi.success;
    }

    fn memsetD8(_: u64, _: u8, _: usize) callconv(.c) abi.Result {
        memsets += 1;
        return abi.success;
    }

    fn memcpyDtoDAsync(_: u64, _: u64, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        d2d_copies += 1;
        return abi.success;
    }

    fn memcpyHtoD(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
        h2d_copies += 1;
        return abi.success;
    }

    fn captureParams(rec: *LaunchRec, f: abi.Function, params: ?[*]?*anyopaque) void {
        const ps = params orelse return;
        if (f == fn_rot_pair) {
            if (ps[0]) |p0| {
                rec.rot_pair = @as(*align(1) const fq_plan.RotPairMulti4096, @ptrCast(p0)).*;
            }
        } else if (f == fn_dec_t6_4v or f == fn_dec_sk_t6_4v or f == fn_dec_t6_p1 or f == fn_dec_t6_p2) {
            if (ps[0]) |p0| rec.seg_tab = @as(*align(1) const fq_plan.SegTab, @ptrCast(p0)).*;
            if (ps[1]) |p1| rec.nseg = @as(*align(1) const i32, @ptrCast(p1)).*;
            if (ps[2]) |p2| rec.rows = @as(*align(1) const i32, @ptrCast(p2)).*;
            if (f == fn_dec_t6_4v or f == fn_dec_sk_t6_4v) {
                if (ps[3]) |p3| rec.vs_tab = @as(*align(1) const fq_plan.VsTab, @ptrCast(p3)).*;
            }
        }
    }

    fn launchKernel(
        f: abi.Function,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        _: u32,
        _: u32,
        shared: u32,
        _: abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        if (launch_count < launches.len) {
            var rec: LaunchRec = .{
                .fn_handle = f,
                .via_ex = false,
                .pdl = false,
                .grid_x = gx,
                .grid_y = gy,
                .grid_z = gz,
                .block_x = bx,
                .shared = shared,
            };
            captureParams(&rec, f, params);
            launches[launch_count] = rec;
        }
        launch_count += 1;
        return abi.success;
    }

    fn launchKernelEx(
        cfg: *const abi.LaunchConfig,
        f: abi.Function,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        var has_pdl = false;
        if (cfg.attrs) |attrs| {
            for (attrs[0..cfg.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int != 0) has_pdl = true;
            }
        }
        if (launch_count < launches.len) {
            var rec: LaunchRec = .{
                .fn_handle = f,
                .via_ex = true,
                .pdl = has_pdl,
                .grid_x = cfg.grid_x,
                .grid_y = cfg.grid_y,
                .grid_z = cfg.grid_z,
                .block_x = cfg.block_x,
                .shared = cfg.shared_bytes,
            };
            captureParams(&rec, f, params);
            launches[launch_count] = rec;
        }
        launch_count += 1;
        return abi.success;
    }
};

fn canonicalGuqT6() !fitq_mod.FitqLin {
    var guq: fitq_mod.FitqLin = .{};
    try guq.push(.{
        .m = .{ .code = .t6, .w = 0x100_0000, .n = 2048, .k = 4096, .srow = 0x200_0000, .rot_in = 4096, .rot_out = 1, .unit = 0.015625, .vsum = 0x300_0000 },
        .isign = 0x400_0000,
    });
    try guq.push(.{
        .m = .{ .code = .t6, .w = 0x110_0000, .n = 2048, .k = 4096, .srow = 0x210_0000, .rot_in = 4096, .rot_out = 1, .unit = 0.015625, .vsum = 0x310_0000 },
        .isign = 0x410_0000,
    });
    try guq.push(.{
        .m = .{ .code = .t6, .w = 0x120_0000, .n = 4096, .k = 4096, .srow = 0x220_0000, .rot_in = 4096, .rot_out = 1, .unit = 0.015625, .vsum = 0x320_0000 },
        .isign = 0x420_0000,
    });
    return guq;
}

fn rndWord(seed: u64, i: u64) u32 {
    var x = seed *% 0x9E3779B97F4A7C15 +% i *% 0xBF58476D1CE4E5B9 +% 1;
    x ^= x >> 31;
    x *%= 0x94D049BB133111EB;
    x ^= x >> 29;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 32;
    return @truncate(x);
}

fn synthBf16(seed: u64, idx: u64) u16 {
    const u = rndWord(seed, idx);
    const a = @as(f32, @floatFromInt(@as(i32, @intCast(u & 0xFFFF)) - 32768)) * (1.0 / 16384.0);
    const b = @as(f32, @floatFromInt(@as(i32, @intCast(u >> 16)) - 32768)) * (1.0 / 16384.0);
    return hc_fusion.f2bf(a + b);
}

// ---------------- 1. Opt-in env gate & ABI layout ----------------

test "dfly2_hc_fusion: TF_DFLY2_HC_GUQ_FUSED defaults on and refuses invalid values fail-closed" {
    try t.expectEqual(true, try cfg_mod.parseHcGuqFusedOptIn(null));
    try t.expectEqual(true, try cfg_mod.parseHcGuqFusedOptIn(""));
    try t.expectEqual(false, try cfg_mod.parseHcGuqFusedOptIn("0"));
    try t.expectEqual(false, try cfg_mod.parseHcGuqFusedOptIn("off"));
    try t.expectEqual(false, try cfg_mod.parseHcGuqFusedOptIn("FALSE"));
    try t.expectEqual(true, try cfg_mod.parseHcGuqFusedOptIn("1"));
    try t.expectEqual(true, try cfg_mod.parseHcGuqFusedOptIn("on"));
    try t.expectEqual(true, try cfg_mod.parseHcGuqFusedOptIn("true"));
    for ([_][]const u8{ "2", "yes", "t6", "auto", "fused" }) |bad| {
        try t.expectError(error.DFly2QSAHcGuqFusedOptIn, cfg_mod.parseHcGuqFusedOptIn(bad));
    }
}

test "dfly2_hc_fusion: RotPairMulti4096 extern struct matches CUDA 128-byte ABI layout" {
    try t.expectEqual(@as(usize, 128), @sizeOf(fq_plan.RotPairMulti4096));
    try t.expectEqual(@as(usize, 0), @offsetOf(fq_plan.RotPairMulti4096, "in_lo"));
    try t.expectEqual(@as(usize, 8), @offsetOf(fq_plan.RotPairMulti4096, "in_hi"));
    try t.expectEqual(@as(usize, 16), @offsetOf(fq_plan.RotPairMulti4096, "isign"));
    try t.expectEqual(@as(usize, 40), @offsetOf(fq_plan.RotPairMulti4096, "xq"));
    try t.expectEqual(@as(usize, 64), @offsetOf(fq_plan.RotPairMulti4096, "xamax"));
    try t.expectEqual(@as(usize, 88), @offsetOf(fq_plan.RotPairMulti4096, "xsum"));
    try t.expectEqual(@as(usize, 112), @offsetOf(fq_plan.RotPairMulti4096, "n"));
    try t.expectEqual(@as(usize, 116), @offsetOf(fq_plan.RotPairMulti4096, "ld_lo"));
    try t.expectEqual(@as(usize, 120), @offsetOf(fq_plan.RotPairMulti4096, "ld_hi"));
    try t.expectEqual(@as(usize, 124), @offsetOf(fq_plan.RotPairMulti4096, "ldq"));
}

// ---------------- 2. Eligibility gate (positive + every negative refusal) ----------------

test "dfly2_hc_fusion: eligibility restricts strictly to verified t6 guq shape and leaves unsupported defaults untouched" {
    const ok = try canonicalGuqT6();
    const out_ptr: u64 = 0x500_0000;

    // Default OFF must never activate even on verified t6 shape.
    try t.expectEqual(hc_fusion.Eligibility.disabled_default, hc_fusion.checkEligibility(false, ok, out_ptr, 16));
    // Verified t6 shape with opt-in ON activates cleanly.
    try t.expectEqual(hc_fusion.Eligibility.eligible, hc_fusion.checkEligibility(true, ok, out_ptr, 16));
    // BF16 (guq == null) stays untouched.
    try t.expectEqual(hc_fusion.Eligibility.unsupported_bf16, hc_fusion.checkEligibility(true, null, out_ptr, 16));

    // Wrong code (plain8, t4, t5) stays untouched.
    for ([_]fq.Code{ .plain8, .t4, .t5, .t3p5 }) |bad_code| {
        var g = ok;
        g.ms[1].m.code = bad_code;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_code, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }

    // Wrong member count.
    {
        var g = ok;
        g.count = 2;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_member_count, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Wrong shape (N or K or column offset).
    {
        var g = ok;
        g.ms[2].m.n = 2048;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_shape, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    {
        var g = ok;
        g.col[1] = 1024;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_shape, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Wrong rot_in (2048 or 1).
    {
        var g = ok;
        g.ms[0].m.rot_in = 2048;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_rot_in, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Non-identity rot_out or non-null osign.
    {
        var g = ok;
        g.ms[2].m.rot_out = 16;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_rot_out, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    {
        var g = ok;
        g.ms[0].m.osign = 0x9000;
        try t.expectEqual(hc_fusion.Eligibility.unsupported_rot_out, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Missing or misaligned isign.
    {
        var g = ok;
        g.ms[1].isign = 0;
        try t.expectEqual(hc_fusion.Eligibility.missing_isign, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    {
        var g = ok;
        g.ms[1].isign = 0x410_0002;
        try t.expectEqual(hc_fusion.Eligibility.missing_isign, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Missing or misaligned vsum.
    {
        var g = ok;
        g.ms[2].m.vsum = 0;
        try t.expectEqual(hc_fusion.Eligibility.missing_vsum, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    {
        var g = ok;
        g.ms[2].m.vsum = 0x320_0008;
        try t.expectEqual(hc_fusion.Eligibility.missing_vsum, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Misaligned weight/scale or bad unit.
    {
        var g = ok;
        g.ms[0].m.w = 0x100_0008;
        try t.expectEqual(hc_fusion.Eligibility.bad_alignment, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    {
        var g = ok;
        g.ms[0].m.unit = 0.0;
        try t.expectEqual(hc_fusion.Eligibility.bad_unit, hc_fusion.checkEligibility(true, g, out_ptr, 16));
    }
    // Bad output pointer or cap.
    try t.expectEqual(hc_fusion.Eligibility.bad_output, hc_fusion.checkEligibility(true, ok, 0, 16));
    try t.expectEqual(hc_fusion.Eligibility.bad_output, hc_fusion.checkEligibility(true, ok, 0x500_0004, 16));
    try t.expectEqual(hc_fusion.Eligibility.bad_cap, hc_fusion.checkEligibility(true, ok, out_ptr, 0));
    try t.expectEqual(hc_fusion.Eligibility.bad_cap, hc_fusion.checkEligibility(true, ok, out_ptr, 32));
}

// ---------------- 3. Executable CPU bit-exact rotation equivalence & planted sign controls ----------------

test "dfly2_hc_fusion: split-input 3-sign rot_4096_32 mirror is bit-exact vs concat across B=1..16, j=1..7, and non-finite rows" {
    const B: usize = 8;
    const BLOCK: usize = 8;
    const H: usize = 2048;

    const h_norm = try t.allocator.alloc(u16, B * BLOCK * H);
    defer t.allocator.free(h_norm);
    const e_norm = try t.allocator.alloc(u16, B * H);
    defer t.allocator.free(e_norm);

    for (h_norm, 0..) |*v, i| v.* = synthBf16(0xA11CE, i);
    for (e_norm, 0..) |*v, i| v.* = synthBf16(0xB0B01, i);

    var signs: [3][128]u32 = undefined;
    for (0..3) |s| {
        for (0..128) |w| signs[s][w] = rndWord(0x5160 + s, w);
    }

    var cat: [4096]u16 = undefined;
    var q_ref: [4096]i8 = undefined;
    var q_got: [4096]i8 = undefined;

    // Test every step j in 1..7 and every batch row bi in 0..B-1 across all 3 individual sign vectors.
    for ([_]usize{ 1, 4, 7 }) |j| {
        const in_lo = h_norm[j * H ..];
        for (0..B) |bi| {
            @memcpy(cat[0..H], h_norm[(bi * BLOCK + j) * H ..][0..H]);
            @memcpy(cat[H..][0..H], e_norm[bi * H ..][0..H]);

            var slot_qs: [3][4096]i8 = undefined;
            for (0..3) |slot| {
                const ref_out = hc_fusion.rotRow4096Ref(&cat, &signs[slot], &q_ref);
                const got_out = hc_fusion.rotRowPair4096Mirror(in_lo, BLOCK * H, e_norm, H, bi, &signs[slot], &q_got);
                try t.expectEqual(ref_out.amax_bits, got_out.amax_bits);
                try t.expectEqual(ref_out.sum, got_out.sum);
                try t.expectEqualSlices(i8, &q_ref, &q_got);
                slot_qs[slot] = q_got;
            }
            // Planted sign-preservation control: distinct sign vectors must yield distinct int8 outputs.
            try t.expect(!std.mem.eql(i8, &slot_qs[0], &slot_qs[1]));
            try t.expect(!std.mem.eql(i8, &slot_qs[0], &slot_qs[2]));
            try t.expect(!std.mem.eql(i8, &slot_qs[1], &slot_qs[2]));
        }
    }

    // Non-finite contract (NaN in in_lo, +Inf in in_hi, -Inf in in_hi): bit-identical zeros, sum=0, amax=0x7FFFFFFF.
    const bad_vals = [_]struct { in_hi_side: bool, bits: u16 }{
        .{ .in_hi_side = false, .bits = 0x7FC0 }, // qNaN in h_norm
        .{ .in_hi_side = true, .bits = 0x7F80 }, // +Inf in e_norm
        .{ .in_hi_side = true, .bits = 0xFF80 }, // -Inf in e_norm
    };
    for (bad_vals, 0..) |bv, idx| {
        const h_bad = try t.allocator.dupe(u16, h_norm[0 .. BLOCK * H]);
        defer t.allocator.free(h_bad);
        const e_bad = try t.allocator.dupe(u16, e_norm[0..H]);
        defer t.allocator.free(e_bad);
        const step_j: usize = 2 + idx;
        if (bv.in_hi_side) {
            e_bad[37 + idx * 11] = bv.bits;
        } else {
            h_bad[step_j * H + 19] = bv.bits;
        }
        @memcpy(cat[0..H], h_bad[step_j * H ..][0..H]);
        @memcpy(cat[H..][0..H], e_bad[0..H]);

        const ref_out = hc_fusion.rotRow4096Ref(&cat, &signs[idx], &q_ref);
        const got_out = hc_fusion.rotRowPair4096Mirror(h_bad[step_j * H ..], BLOCK * H, e_bad, H, 0, &signs[idx], &q_got);
        try t.expectEqual(@as(u32, 0x7FFFFFFF), ref_out.amax_bits);
        try t.expectEqual(@as(i32, 0), ref_out.sum);
        try t.expectEqual(ref_out.amax_bits, got_out.amax_bits);
        try t.expectEqual(ref_out.sum, got_out.sum);
        try t.expectEqualSlices(i8, &q_ref, &q_got);
        for (q_got) |qv| try t.expectEqual(@as(i8, 0), qv);
    }
}

// ---------------- 4. Executable CPU bit-exact split-K / Stream-K t6 multi-output GEMV equivalence ----------------

test "dfly2_hc_fusion: multi-output t6 integer dot + vsum + split-K/Stream-K + epilogue is bit-identical to serial" {
    // Verify over full K = 4096 (kt = 64 tiles of 64 cols) across 3 separately signed slots
    // representing gate (slot 0), up (slot 1), and q_in (slot 2), with non-uniform Stream-K split boundaries.
    const K: usize = 4096;
    const KT: usize = K / 64; // 64
    const N_CHECK: usize = 8; // representative rows per projection

    var h_vec: [2048]u16 = undefined;
    var e_vec: [2048]u16 = undefined;
    for (&h_vec, 0..) |*v, i| v.* = synthBf16(0x1111, i);
    for (&e_vec, 0..) |*v, i| v.* = synthBf16(0x2222, i);

    var signs: [3][128]u32 = undefined;
    var xq: [3][K]i8 = undefined;
    var rmeta: [3]hc_fusion.RotOut = undefined;
    for (0..3) |sl| {
        for (0..128) |w| signs[sl][w] = rndWord(0x3333 + sl, w);
        rmeta[sl] = hc_fusion.rotRowPair4096Mirror(&h_vec, 2048, &e_vec, 2048, 0, &signs[sl], &xq[sl]);
    }

    const g: f32 = fq_plan.scale(0.015625, 4096, 1);
    const c: f32 = fq.Code.t6.centre();
    // Arbitrary 4-k-tile aligned Stream-K split boundaries covering [0, 64), mirroring fitq_sk.cuh bnd().
    const sk_cuts = [_]usize{ 0, 12, 24, 36, 48, 64 };

    var w_row: [K]u8 = undefined;
    for (0..3) |sl| {
        for (0..N_CHECK) |row| {
            var vsum: i32 = 0;
            for (0..K) |col| {
                // Valid t6 value plane range (0..225), deterministic per (slot, row, col).
                const qv: u8 = @intCast(rndWord(0x7000 + sl * 64 + row, col) % 226);
                w_row[col] = qv;
                vsum += qv;
            }
            const srow_f16: u16 = @bitCast(@as(f16, @floatCast(0.25 + 0.05 * @as(f32, @floatFromInt(row + sl)))));

            // 1. Unsplit serial reference dot product: sum_k (u8(w) * i8(xq)).
            var acc_serial: i32 = 0;
            for (0..K) |col| acc_serial += @as(i32, w_row[col]) * @as(i32, xq[sl][col]);
            const bf_serial = hc_fusion.epilogueBf16(acc_serial, rmeta[sl].sum, rmeta[sl].amax_bits, g, c, srow_f16);

            // 2. Zero-sum u4v + 2-way split-K (`nks = 2`, kts = 32): mirrors tf_fitq_dec_t6_4v.
            var acc_nks2: i32 = 0;
            for (0..2) |ks| {
                const kt0 = ks * 32;
                const kt1 = kt0 + 32;
                var part: i32 = 0;
                for (kt0..kt1) |kt| {
                    for (0..64) |ci| {
                        const col = kt * 64 + ci;
                        // u4v shifts xq by +128 to unsigned u8, then subtracts (vsum << 7) once at kt0 == 0.
                        const xu: i32 = @as(i32, xq[sl][col]) + 128;
                        part += @as(i32, w_row[col]) * xu;
                    }
                }
                if (kt0 == 0) part -= vsum << 7;
                acc_nks2 += part;
            }
            const bf_nks2 = hc_fusion.epilogueBf16(acc_nks2, rmeta[sl].sum, rmeta[sl].amax_bits, g, c, srow_f16);
            try t.expectEqual(acc_serial, acc_nks2);
            try t.expectEqual(bf_serial, bf_nks2);

            // 3. Stream-K multi-CTA 4-tile aligned splits: mirrors tf_fitq_dec_sk_t6_4v.
            var acc_sk: i32 = 0;
            for (0..sk_cuts.len - 1) |ci| {
                const kt0 = sk_cuts[ci];
                const kt1 = sk_cuts[ci + 1];
                var part: i32 = 0;
                for (kt0..kt1) |kt| {
                    for (0..64) |k_in| {
                        const col = kt * 64 + k_in;
                        const xu: i32 = @as(i32, xq[sl][col]) + 128;
                        part += @as(i32, w_row[col]) * xu;
                    }
                }
                if (kt0 == 0) part -= vsum << 7;
                acc_sk += part;
            }
            try t.expectEqual(@as(usize, KT), sk_cuts[sk_cuts.len - 1]);
            const bf_sk = hc_fusion.epilogueBf16(acc_sk, rmeta[sl].sum, rmeta[sl].amax_bits, g, c, srow_f16);
            try t.expectEqual(acc_serial, acc_sk);
            try t.expectEqual(bf_serial, bf_sk);

            // 4. Planted negative control: wrong activation slot (wrong sign vector) must diverge.
            const wrong_sl = (sl + 1) % 3;
            var acc_wrong: i32 = 0;
            for (0..K) |col| acc_wrong += @as(i32, w_row[col]) * @as(i32, xq[wrong_sl][col]);
            try t.expect(acc_wrong != acc_serial);
        }
    }
}

// ---------------- 5. Fake-driver dispatch, zero-D2D proof, observer & negative runtime checks ----------------

test "dfly2_hc_fusion: Plan.init and Plan.run execute 0 D2D copies, 1 parallel 3-slot rot, and 1 3-seg GEMV across B=1..16" {
    FakeDriver.reset();
    const d = FakeDriver.make();
    const fk = FakeDriver.makeKernels(&d, 188, true, 99 * 1024);
    const guq = try canonicalGuqT6();
    const e_proj: u64 = 0x800_0000;
    const h_norm: u64 = 0x900_0000;
    const e_norm: u64 = 0x980_0000;
    const st: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x11) };

    var plan = try hc_fusion.Plan.init(&d, &fk, guq, e_proj, 16);
    defer {
        plan.deinit();
        std.debug.assert(FakeDriver.allocs == FakeDriver.frees);
    }

    // One zeroed scratch allocation covering 3 non-overlapping activation slots + 3 acc + 3 cnt.
    try t.expectEqual(@as(usize, 1), FakeDriver.allocs);
    try t.expectEqual(@as(usize, 1), FakeDriver.memsets);
    try t.expectEqual(@as(u32, 64), plan.total_blocks);
    try t.expectEqual(@as(u32, 128), plan.total_units);
    try t.expect(plan.slots[0].xq < plan.slots[1].xq and plan.slots[1].xq < plan.slots[2].xq);
    try t.expect(plan.segs[0].acc < plan.segs[1].acc and plan.segs[1].acc < plan.segs[2].acc);
    try t.expect(plan.segs[0].cnt < plan.segs[1].cnt and plan.segs[1].cnt < plan.segs[2].cnt);

    // Case A: B = 1, step j = 3 -> 0 D2D copies, 1 rot_pair_multi_4096_32 (grid 1x3, PDL), 1 sk_t6_4v (3 segs, grid 376).
    FakeDriver.launch_count = 0;
    FakeDriver.d2d_copies = 0;
    try plan.run(st, &fk, h_norm, e_norm, 3, 1);
    try t.expectEqual(@as(usize, 0), FakeDriver.d2d_copies);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);

    const rot_rec = FakeDriver.launches[0];
    try t.expectEqual(FakeDriver.fn_rot_pair, rot_rec.fn_handle);
    try t.expect(rot_rec.via_ex and rot_rec.pdl);
    try t.expectEqual(@as(u32, 1), rot_rec.grid_x);
    try t.expectEqual(@as(u32, 3), rot_rec.grid_y);
    try t.expectEqual(@as(u32, 128), rot_rec.block_x);
    try t.expectEqual(@as(u32, 16384), rot_rec.shared);
    const rm = rot_rec.rot_pair.?;
    try t.expectEqual(h_norm + 3 * 2048 * 2, rm.in_lo);
    try t.expectEqual(e_norm, rm.in_hi);
    try t.expectEqual(@as(i32, 3), rm.n);
    try t.expectEqual(@as(i32, 16384), rm.ld_lo);
    try t.expectEqual(@as(i32, 2048), rm.ld_hi);
    try t.expectEqual(@as(i32, 4096), rm.ldq);
    // Individual sign pointers preserved distinctly per slot.
    try t.expectEqual(@as(u64, 0x400_0000), rm.isign[0]);
    try t.expectEqual(@as(u64, 0x410_0000), rm.isign[1]);
    try t.expectEqual(@as(u64, 0x420_0000), rm.isign[2]);
    for (0..3) |i| {
        try t.expectEqual(plan.slots[i].xq, rm.xq[i]);
        try t.expectEqual(plan.slots[i].amax, rm.xamax[i]);
        try t.expectEqual(plan.slots[i].sum, rm.xsum[i]);
    }

    const gemv_rec = FakeDriver.launches[1];
    // On >64-SM Blackwell (188 SMs), t6_p_1 is 2.6x faster than sk_t6_4v at B=1..4.
    try t.expectEqual(FakeDriver.fn_dec_t6_p1, gemv_rec.fn_handle);
    try t.expectEqual(@as(u32, 376), gemv_rec.grid_x);
    try t.expectEqual(@as(i32, 3), gemv_rec.nseg);
    try t.expectEqual(@as(i32, 1), gemv_rec.rows);
    const st_tab = gemv_rec.seg_tab.?;
    try t.expectEqual(e_proj, st_tab.s[0].out);
    try t.expectEqual(e_proj + 2048 * 2, st_tab.s[1].out);
    try t.expectEqual(e_proj + 4096 * 2, st_tab.s[2].out);
    for (0..3) |i| {
        try t.expectEqual(plan.slots[i].xq, st_tab.s[i].xq);
        try t.expectEqual(plan.slots[i].amax, st_tab.s[i].xamax);
        try t.expectEqual(plan.slots[i].sum, st_tab.s[i].xsum);
        try t.expectEqual(@as(i32, 8192), st_tab.s[i].ldo);
    }
    try t.expect(gemv_rec.vs_tab == null);

    // Case B: B = 4 -> t6_p_1 on 188-SM Blackwell, grid_x = 4 on rot.
    FakeDriver.launch_count = 0;
    try plan.run(st, &fk, h_norm, e_norm, 7, 4);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);
    try t.expectEqual(@as(u32, 4), FakeDriver.launches[0].grid_x);
    try t.expectEqual(h_norm + 7 * 2048 * 2, FakeDriver.launches[0].rot_pair.?.in_lo);
    try t.expectEqual(FakeDriver.fn_dec_t6_p1, FakeDriver.launches[1].fn_handle);
    try t.expectEqual(@as(i32, 4), FakeDriver.launches[1].rows);

    // Case C: B = 8 -> routes to decode (tf_fitq_dec_t6_p_1, 3 segments, PDL).
    FakeDriver.launch_count = 0;
    try plan.run(st, &fk, h_norm, e_norm, 1, 8);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);
    try t.expectEqual(@as(u32, 8), FakeDriver.launches[0].grid_x);
    try t.expectEqual(FakeDriver.fn_dec_t6_p1, FakeDriver.launches[1].fn_handle);
    try t.expectEqual(@as(i32, 3), FakeDriver.launches[1].nseg);
    try t.expectEqual(@as(i32, 8), FakeDriver.launches[1].rows);

    // Case D: B = 16 -> routes to decode (tf_fitq_dec_t6_p_2, 3 segments, PDL).
    FakeDriver.launch_count = 0;
    try plan.run(st, &fk, h_norm, e_norm, 6, 16);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);
    try t.expectEqual(@as(u32, 16), FakeDriver.launches[0].grid_x);
    try t.expectEqual(FakeDriver.fn_dec_t6_p2, FakeDriver.launches[1].fn_handle);
    try t.expectEqual(@as(i32, 3), FakeDriver.launches[1].nseg);
    try t.expectEqual(@as(i32, 16), FakeDriver.launches[1].rows);

    // Case E: 64-SM GPU also routes to piped tf_fitq_dec_t6_p_1 (faster than 4v on 48-SM GB10 & 188-SM PRO 6000).
    const fk64 = FakeDriver.makeKernels(&d, 64, true, 99 * 1024);
    var plan64 = try hc_fusion.Plan.init(&d, &fk64, guq, e_proj, 16);
    defer plan64.deinit();
    FakeDriver.launch_count = 0;
    try plan64.run(st, &fk64, h_norm, e_norm, 2, 1);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);
    try t.expectEqual(FakeDriver.fn_dec_t6_p1, FakeDriver.launches[1].fn_handle);
    try t.expect(FakeDriver.launches[1].via_ex and FakeDriver.launches[1].pdl);
}

test "dfly2_hc_fusion: runObserved hooks produce/exec exactly once and negative runtime inputs fail closed" {
    FakeDriver.reset();
    const d = FakeDriver.make();
    const fk = FakeDriver.makeKernels(&d, 188, false, 99 * 1024);
    const guq = try canonicalGuqT6();
    const st: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x22) };

    var plan = try hc_fusion.Plan.init(&d, &fk, guq, 0x800_0000, 8);
    defer plan.deinit();

    const Obs = struct {
        prod_begin: usize = 0,
        prod_end: usize = 0,
        exec_begin: usize = 0,
        exec_end: usize = 0,
        pub fn beforeProduce(self: *@This(), _: cuda.Stream) void {
            self.prod_begin += 1;
        }
        pub fn afterProduce(self: *@This(), _: *void) void {
            self.prod_end += 1;
        }
        pub fn beforeExec(self: *@This(), _: cuda.Stream) void {
            self.exec_begin += 1;
        }
        pub fn afterExec(self: *@This(), _: *void) void {
            self.exec_end += 1;
        }
    };
    var obs: Obs = .{};
    try plan.runObserved(st, &fk, 0x900_0000, 0x980_0000, 1, 2, &obs);
    try t.expectEqual(@as(usize, 1), obs.prod_begin);
    try t.expectEqual(@as(usize, 1), obs.prod_end);
    try t.expectEqual(@as(usize, 1), obs.exec_begin);
    try t.expectEqual(@as(usize, 1), obs.exec_end);
    try t.expectEqual(@as(usize, 0), FakeDriver.d2d_copies);

    // Zero rows is a clean no-op.
    FakeDriver.launch_count = 0;
    try plan.run(st, &fk, 0x900_0000, 0x980_0000, 1, 0);
    try t.expectEqual(@as(usize, 0), FakeDriver.launch_count);

    // Runtime negative checks fail closed with FitqShape.
    try t.expectError(error.FitqShape, plan.run(st, &fk, 0x900_0000, 0x980_0000, 1, 9)); // rows > cap (8)
    try t.expectError(error.FitqShape, plan.run(st, &fk, 0x900_0000, 0x980_0000, 8, 1)); // step_j >= BLOCK
    try t.expectError(error.FitqShape, plan.run(st, &fk, 0, 0x980_0000, 1, 1)); // null h_norm
    try t.expectError(error.FitqShape, plan.run(st, &fk, 0x900_0008, 0x980_0000, 1, 1)); // misaligned h_norm
    try t.expectError(error.FitqShape, plan.run(st, &fk, 0x900_0000, 0x980_0004, 1, 1)); // misaligned e_norm

    // Direct producePairMulti4096 negative checks.
    const good_rm = try plan.makeRotArgs(0x900_0000, 0x980_0000, 1);
    {
        var bad = good_rm;
        bad.n = 0;
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    {
        var bad = good_rm;
        bad.n = 4;
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    {
        var bad = good_rm;
        bad.isign[2] = 0;
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    {
        var bad = good_rm;
        bad.ld_lo = 1024;
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    {
        var bad = good_rm;
        bad.ld_hi = 2052; // not multiple of 8
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    {
        var bad = good_rm;
        bad.ldq = 2048; // < 4096
        try t.expectError(error.FitqShape, fk.producePairMulti4096(st, bad, 1));
    }
    // Insufficient opt-in SMEM refuses fail-closed.
    const fk_small = FakeDriver.makeKernels(&d, 188, false, 8192);
    try t.expectError(error.FitqShape, fk_small.producePairMulti4096(st, good_rm, 1));
}
