//! Shared FITQ 1.0 optimized kernels: 1-warp predec, direct-sW dense/MoE prefill, Split-K, small-row Stream-K.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");

const Code = host.Code;
const Seg = host.Seg;
const codes = std.enums.values(Code);
const dec_threads = 32 * host.decode_warps;
pub const pre_sk_max_tiles: u32 = 64;
const pre_sk_max_slices: u32 = 192;
const pre_sk_buf_bytes: usize = pre_sk_max_slices * 16384 * 4;
const pre_sk_total_bytes: usize = pre_sk_buf_bytes + pre_sk_max_tiles * 4;

fn decShared(ntx: u32) u32 {
    return host.decode_warps * 8 * @as(u32, @min(ntx, 4)) * 128 * 4 + 16;
}

/// Dynamic Split-K split count for `ntiles` <= 64 targeting ~2 waves on `sms` SMs (capped at 8 and sk_buf slices).
pub fn preSkSplits(ntiles: u32, sms: u32) u32 {
    if (ntiles == 0 or ntiles > pre_sk_max_tiles or sms == 0) return 1;
    const want = @max(@as(u32, 1), (2 * sms) / ntiles);
    return @min(@as(u32, 8), @min(want, pre_sk_max_slices / ntiles));
}

/// Dense prefill Split-K eligibility: narrow-N / large-K shapes with <= 64 output tiles and kt >= 64 (K >= 4096).
pub fn preSkOk(blocks: u32, k_most: u32, rows: u32) bool {
    if (blocks == 0 or rows == 0 or ((k_most + 63) / 64) < 64) return false;
    return @as(u64, blocks) * ((@as(u64, rows) + 127) / 128) <= pre_sk_max_tiles;
}

/// On >64-SM GPUs (e.g. 188-SM PRO 6000), small-row (`rows <= 128`) K >= 2048 (`kt >= 32`) shapes with
/// `<= 64` output blocks severely underfill the GPU under `pre8` (4..64 CTAs); Split-K `pre1c_sk_w3` natively
/// supports `nh_tot >= 24` and fills 32..192 CTAs at 2.5-4x higher speed.
pub fn preSkOkForSms(blocks: u32, k_most: u32, rows: u32, sms: u32) bool {
    if (preSkOk(blocks, k_most, rows)) return true;
    if (sms > 64 and rows > 0 and rows <= 128 and blocks > 0 and blocks <= pre_sk_max_tiles and ((k_most + 63) / 64) >= 32) {
        return true;
    }
    return false;
}

/// Allocate dense Split-K scratch (`sk_buf` + once-zeroed `sk_cnt` counters, self-zeroed by last arriver).
pub fn initPreSk(d: *const Driver) !DeviceBuffer {
    var buf = try DeviceBuffer.alloc(d, pre_sk_total_bytes);
    errdefer buf.free();
    try buf.upload(pre_sk_buf_bytes, std.mem.asBytes(&@as([pre_sk_max_tiles]u32, @splat(0))));
    return buf;
}

/// Stream-K 1..16-row eligibility: all segments have acc/cnt, min_kt >= min_k_tiles, and wave efficiency < 90%.
pub fn skSmallOk(segs: []const Seg, slots: u32, min_k_tiles: i32) bool {
    if (segs.len == 0 or slots == 0) return false;
    for (segs) |sg| {
        if (sg.acc == 0 or sg.cnt == 0 or sg.kt < min_k_tiles) return false;
    }
    const last = segs[segs.len - 1];
    const units: u64 = @intCast(@max(last.unit0 + last.units, 0));
    if (units == 0) return false;
    const sl: u64 = slots;
    const waves = (units + sl - 1) / sl;
    return units * 10 < waves * sl * 9;
}

fn segBlocks(segs: []const Seg) u32 {
    var b: u32 = 0;
    for (segs) |sg| b += @intCast(sg.n128 >> 7);
    return b;
}

fn skGrid(segs: []const Seg, slots: u32) u32 {
    var tiles: u64 = 0;
    for (segs) |sg| tiles += @as(u64, @intCast(sg.n128 >> 7)) * @as(u64, @intCast(sg.kt));
    const max_ctas: u64 = @max(tiles / 4, 1);
    return @intCast(@min(@as(u64, slots), max_ctas));
}

fn sk16Index(c: Code) ?usize {
    return switch (c) {
        .t3p5 => 0,
        .t4 => 1,
        .t5 => 2,
        .t6 => 3,
        .plain8 => 4,
        else => null,
    };
}

fn fq10Index(c: Code) ?usize {
    return switch (c) {
        .t3p5 => 0,
        .t4 => 1,
        .t5 => 2,
        .t6 => 3,
        else => null,
    };
}

fn pre8UniIndex(c: Code) ?usize {
    return switch (c) {
        .t3p5 => 0,
        .t4 => 1,
        .t5 => 2,
        else => null,
    };
}

pub fn pre8UniShared(idx: usize) u32 {
    const sh = [3]u32{ 36864, 38400, 41472 };
    return sh[idx];
}

pub const Kernels = struct {
    predec1w_fns: [codes.len]Function,
    t3p5_4v_mb3_fns: [2]Function,
    t3p5_4v_mb3_grid: [2]u32,
    plain8_hp2_fns: [2]Function,
    plain8_hp2_grid: [2]u32,
    sk4v_fns: [4]Function,
    sk4v_grid: [4]u32,
    sk8_fns: [4]Function,
    sk8_grid: [4]u32,
    sk16_fns: [5]Function,
    sk16_grid: [5]u32,
    plain8_4c_fns: [2]Function,
    plain8_4c_grid: [2]u32,
    plain8_u1_fns: [2]Function,
    plain8_u1_grid: [2]u32,
    plain8_u1_qtr_fn: Function,
    plain8_u1_qtr_grid: u32,
    pre1c_w3_fns: [2]Function,
    pre_plain8_w3_fns: [2]Function,
    pre_plain8_hc_up_mix_fn: Function,
    pre1c_sk_w3_fn: Function,
    pre_plain8_sk_w3_fn: Function,
    pre4_w3_fns: [3][2]Function,
    pre8_w3_fns: [2][2]Function,
    pre8_uni_w3_fns: [3][3]Function,
    sk: ?DeviceBuffer,
    sms: u32,
    smem_optin: u32,
    pdl: bool,

    pub fn load(d: *const Driver, dec_mod: Module, pre_mod: Module, sms: u32, smem_optin: u32, pdl: bool) !Kernels {
        var r: Kernels = undefined;
        r.sk = null;
        r.sms = sms;
        r.smem_optin = smem_optin;
        r.pdl = pdl;
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const p1w3 = try pre_mod.function("tf_fitq_pre1c_w3" ++ suffix);
            if (host.promptCompactFits(smem_optin)) try p1w3.allowDynamicShared(49152);
            r.pre1c_w3_fns[v] = p1w3;
            const p8w3 = try pre_mod.function("tf_fitq_pre_plain8_direct_w3" ++ suffix);
            if (host.promptCompactFits(smem_optin)) try p8w3.allowDynamicShared(49152);
            r.pre_plain8_w3_fns[v] = p8w3;
            const p84 = try dec_mod.function("tf_fitq_dec_plain8_4c" ++ suffix);
            r.plain8_4c_fns[v] = p84;
            r.plain8_4c_grid[v] = sms * @max(try p84.occupancy(dec_threads, decShared(2)), 1);
            const p8u1 = try dec_mod.function("tf_fitq_dec_plain8_u1" ++ suffix);
            r.plain8_u1_fns[v] = p8u1;
            r.plain8_u1_grid[v] = sms * @max(try p8u1.occupancy(256, 0), 1);
        }
        r.plain8_u1_qtr_fn = try dec_mod.function("tf_fitq_dec_plain8_u1_qtr");
        r.plain8_u1_qtr_grid = sms * @max(try r.plain8_u1_qtr_fn.occupancy(128, 0), 1);
        r.pre_plain8_hc_up_mix_fn = try pre_mod.function("tf_fitq_pre_plain8_hc_up_mix_d2048");
        if (host.promptCompactFits(smem_optin)) try r.pre_plain8_hc_up_mix_fn.allowDynamicShared(41472);
        r.pre1c_sk_w3_fn = try pre_mod.function("tf_fitq_pre1c_sk_w3");
        r.pre_plain8_sk_w3_fn = try pre_mod.function("tf_fitq_pre_plain8_sk_w3");
        if (host.promptCompactFits(smem_optin)) {
            try r.pre1c_sk_w3_fn.allowDynamicShared(49152);
            try r.pre_plain8_sk_w3_fn.allowDynamicShared(49152);
        }
        inline for (codes, 0..) |c, ci| {
            r.predec1w_fns[ci] = try pre_mod.function("tf_fitq_predec1w_" ++ @tagName(c));
        }
        const p4_w3_names = [3][2][:0]const u8{
            .{ "tf_fitq_pre4_mix_l3_w3_rf", "tf_fitq_pre4_mix_l3_w3_out" },
            .{ "tf_fitq_pre4_mix_t6_w3_rf", "tf_fitq_pre4_mix_t6_w3_out" },
            .{ "tf_fitq_pre4_mix_w3_rf", "tf_fitq_pre4_mix_w3_out" },
        };
        for (0..3) |t4| for (0..2) |sc| {
            r.pre4_w3_fns[t4][sc] = try pre_mod.function(p4_w3_names[t4][sc]);
        };
        const p8_w3_names = [2][2][:0]const u8{
            .{ "tf_fitq_pre8_mix_t6_w3_rf", "tf_fitq_pre8_mix_t6_w3_out" },
            .{ "tf_fitq_pre8_mix_w3_rf", "tf_fitq_pre8_mix_w3_out" },
        };
        for (0..2) |p8| for (0..2) |sc| {
            const fw = try pre_mod.function(p8_w3_names[p8][sc]);
            if (p8 == 1 and smem_optin >= 50688) try fw.allowDynamicShared(50688);
            r.pre8_w3_fns[p8][sc] = fw;
        };
        const p8_uni_names = [3][3][:0]const u8{
            .{ "tf_fitq_pre8_w3_t3p5_rf", "tf_fitq_pre8_w3_t3p5_out", "tf_fitq_pre8_w3_t3p5_out_bf16" },
            .{ "tf_fitq_pre8_w3_t4_rf", "tf_fitq_pre8_w3_t4_out", "tf_fitq_pre8_w3_t4_out_bf16" },
            .{ "tf_fitq_pre8_w3_t5_rf", "tf_fitq_pre8_w3_t5_out", "tf_fitq_pre8_w3_t5_out_bf16" },
        };
        for (0..3) |ui| for (0..3) |sc| {
            r.pre8_uni_w3_fns[ui][sc] = try pre_mod.function(p8_uni_names[ui][sc]);
        };
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try dec_mod.function("tf_fitq_dec_t3p5_4v_mb3" ++ suffix);
            r.t3p5_4v_mb3_fns[v] = f;
            r.t3p5_4v_mb3_grid[v] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
            const hp2 = try dec_mod.function("tf_fitq_dec_plain8_hp_2" ++ suffix);
            r.plain8_hp2_fns[v] = hp2;
            r.plain8_hp2_grid[v] = sms * @max(try hp2.occupancy(dec_threads, decShared(2)), 1);
        }
        inline for (.{ "t3p5", "t4", "t5", "t6" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm ++ "_4v");
            r.sk4v_fns[i] = f;
            r.sk4v_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        inline for (.{ "t3p5_p3_1", "t4_p3_1", "t5_p3_1", "t6_p_1" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm);
            r.sk8_fns[i] = f;
            r.sk8_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        inline for (.{ "t3p5_p_2", "t4_p_2", "t5_p_2", "t6_p_2", "plain8_p3_2" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm);
            r.sk16_fns[i] = f;
            r.sk16_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(2)), 1);
        }
        if (host.promptCompactFits(smem_optin)) r.sk = try initPreSk(d);
        return r;
    }

    pub fn unload(r: *Kernels) void {
        if (r.sk) |*b| {
            b.free();
            r.sk = null;
        }
    }

    pub fn skPtr(r: *const Kernels) u64 {
        return if (r.sk) |b| b.ptr else 0;
    }

    pub fn launchPredec1w(r: *const Kernels, s: Stream, code: Code, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.predec1w_fns[@intFromEnum(code)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, a);
    }

    pub fn tryLaunchU4v(r: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, v: usize, a: *launch.Args) !bool {
        if (rows > 4) return false;
        const fi = fq10Index(code) orelse return false;
        if (v == 0 and skSmallOk(segs, r.sk4v_grid[fi], 64)) {
            const grid = skGrid(segs, r.sk4v_grid[fi]);
            try launch.launch(r.sk4v_fns[fi], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
            return true;
        }
        if (code == .t3p5) {
            try launch.launch(r.t3p5_4v_mb3_fns[v], .{ .grid = .{ .x = r.t3p5_4v_mb3_grid[v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1), .pdl = r.pdl }, s, a);
            return true;
        }
        return false;
    }

    pub fn tryLaunchSkSmall(r: *const Kernels, s: Stream, code: Code, segs: []const Seg, t: usize, v: usize, a: *launch.Args) !bool {
        if (v != 0 or t >= 2) return false;
        const nb = segBlocks(segs);
        if (nb >= r.sms) return false;
        if (t == 0) {
            const fi = fq10Index(code) orelse return false;
            if (!skSmallOk(segs, r.sk8_grid[fi], 128)) return false;
            const grid = skGrid(segs, r.sk8_grid[fi]);
            try launch.launch(r.sk8_fns[fi], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
            return true;
        }
        const idx = sk16Index(code) orelse return false;
        if (!skSmallOk(segs, r.sk16_grid[idx], 128)) return false;
        const grid = skGrid(segs, r.sk16_grid[idx]);
        try launch.launch(r.sk16_fns[idx], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, a);
        return true;
    }

    pub fn launchPlain8Hp2(r: *const Kernels, s: Stream, v: usize, total_units: u32, a: *launch.Args) !void {
        const grid = @min(r.plain8_hp2_grid[v], @max(total_units, 1));
        try launch.launch(r.plain8_hp2_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2), .pdl = r.pdl }, s, a);
    }

    pub fn launchPre4Rf(r: *const Kernels, s: Stream, tier: usize, scatter: bool, grid: u32, a: *launch.Args) !void {
        const f = r.pre4_w3_fns[tier][@intFromBool(scatter)];
        const sh: u32 = if (tier == 2) 37392 else 31248;
        try launch.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = sh }, s, a);
    }

    pub fn launchPre8Rf(r: *const Kernels, s: Stream, has_p8: bool, scatter: bool, grid: u32, a: *launch.Args) !void {
        const f = r.pre8_w3_fns[@intFromBool(has_p8)][@intFromBool(scatter)];
        const sh: u32 = if (has_p8) 50688 else 44544;
        try launch.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = sh }, s, a);
    }

    pub fn tryLaunchPre8Uni(
        r: *const Kernels,
        s: Stream,
        code: Code,
        segs: u64,
        counts: u64,
        nseg: u32,
        per_u: u32,
        y_f32: u64,
        ldy: u32,
        members: u64,
        hdn_base: u64,
    ) !bool {
        return r.tryLaunchPre8UniMode(s, code, segs, counts, nseg, per_u, y_f32, ldy, members, hdn_base, false);
    }

    pub fn tryLaunchPre8UniMode(
        r: *const Kernels,
        s: Stream,
        code: Code,
        segs: u64,
        counts: u64,
        nseg: u32,
        per_u: u32,
        y_out: u64,
        ldy: u32,
        members: u64,
        hdn_base: u64,
        y_bf16: bool,
    ) !bool {
        const idx = pre8UniIndex(code) orelse return false;
        if (nseg == 0) return true;
        if (per_u == 0 or segs % 8 != 0) return error.FitqShape;
        const scatter = y_out != 0;
        const sc_idx: usize = if (!scatter) 0 else if (y_bf16) 2 else 1;
        const grid = nseg * per_u;
        var a: launch.Args = .{};
        a.add(segs);
        a.add(counts);
        a.add(@as(i32, @intCast(nseg)));
        a.add(@as(i32, @intCast(per_u)));
        if (scatter) {
            a.add(y_out);
            a.add(@as(i32, @intCast(ldy)));
            a.add(members);
            a.add(hdn_base);
        }
        try launch.launch(r.pre8_uni_w3_fns[idx][sc_idx], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = pre8UniShared(idx) }, s, &a);
        return true;
    }

    pub fn launchPlain8Direct(r: *const Kernels, s: Stream, v: usize, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.pre_plain8_w3_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, a);
    }

    pub fn launchPlain8HcUpMix(r: *const Kernels, s: Stream, segs: u64, norm: u64, mixed: u64, xsm: u64, rows: u32) !void {
        const ntb = (rows + 63) / 64;
        const grid: u32 = 16 * ntb;
        var a: launch.Args = .{};
        a.add(segs);
        a.add(norm);
        a.add(mixed);
        a.add(xsm);
        a.add(@as(i32, @intCast(rows)));
        try launch.launch(r.pre_plain8_hc_up_mix_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 41472 }, s, &a);
    }

    pub fn launchPre1cW3(r: *const Kernels, s: Stream, v: usize, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.pre1c_w3_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, a);
    }

    pub fn tryLaunchPlain8SkW3(r: *const Kernels, s: Stream, segs: u64, nseg: u32, blocks: u32, rows: u32) !bool {
        const sk_ptr = r.skPtr();
        const ntb = (rows + 127) / 128;
        const ntiles = @as(u64, blocks) * ntb;
        if (ntiles == 0 or ntiles > pre_sk_max_tiles or sk_ptr == 0) return false;
        const nsplits = preSkSplits(@intCast(ntiles), r.sms);
        if (nsplits <= 1) return false;
        const grid: u32 = @intCast(ntiles * nsplits);
        const sk_cnt = sk_ptr + pre_sk_buf_bytes;
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
        try launch.launch(r.pre_plain8_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
        return true;
    }

    pub fn launchPreSkW3(r: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, tab_len: usize, k_most: u32, sk_in: u64) !bool {
        const sk_ptr = if (sk_in != 0) sk_in else r.skPtr();
        const ntb = (rows + 127) / 128;
        const ntiles = @as(u64, blocks) * ntb;
        if (ntiles == 0 or ntiles > pre_sk_max_tiles or sk_ptr == 0) return false;
        const nsplits = preSkSplits(@intCast(ntiles), r.sms);
        if (nsplits <= 1) return false;
        const grid: u32 = @intCast(ntiles * nsplits);
        const sk_cnt = sk_ptr + pre_sk_buf_bytes;
        if (code == .plain8) {
            var a: launch.Args = .{};
            inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
            try launch.launch(r.pre_plain8_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
            return true;
        }
        if (tab == 0 or host.onceBytes(blocks, k_most) > tab_len) return false;
        const nch2: u32 = (k_most + 127) / 128;
        var p: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), tab, @as(i32, @intCast(nch2)) }) |x| p.add(x);
        try r.launchPredec1w(s, code, blocks * nch2, &p);
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), tab, @as(i32, @intCast(nch2)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
        try launch.launch(r.pre1c_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
        return true;
    }

    pub fn launchPlain8_4c(r: *const Kernels, s: Stream, v: usize, a: *launch.Args) !void {
        try launch.launch(r.plain8_4c_fns[v], .{ .grid = .{ .x = r.plain8_4c_grid[v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, a);
    }

    pub fn launchPlain8U1(r: *const Kernels, s: Stream, v: usize, segs: []const Seg) !void {
        var tab = try host.SegTab.of(segs);
        const total_nb = segBlocks(segs);
        var unit0: i32 = 0;
        var all_bo1: bool = true;
        var all_nks1: bool = true;
        for (0..segs.len) |i| {
            var sg = &tab.s[i];
            const nb: i32 = @intCast(sg.n128 >> 7);
            var nks: i32 = 1;
            if (sg.nks > 1 and total_nb > 0 and total_nb * 3 <= r.sms) {
                const want: i32 = @intCast(@min(@as(u32, @intCast(@divTrunc(sg.kt, 12))), r.sms / total_nb));
                nks = @max(1, @min(sg.nks, want));
            }
            if (sg.bo != 1) all_bo1 = false;
            if (nks != 1) all_nks1 = false;
            sg.nks = nks;
            sg.kts = @divTrunc(sg.kt + nks - 1, nks);
            sg.unit0 = unit0;
            sg.units = nb * nks;
            unit0 += sg.units;
        }
        const total_units: u32 = @intCast(@max(unit0, 1));
        var a: launch.Args = .{};
        a.add(tab);
        a.add(@as(i32, @intCast(segs.len)));
        if (v == 0 and all_bo1 and all_nks1 and total_nb > 0 and total_nb < r.sms) {
            const qtr_grid = @min(r.plain8_u1_qtr_grid, total_units * 4);
            try launch.launch(r.plain8_u1_qtr_fn, .{ .grid = .{ .x = qtr_grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .pdl = r.pdl }, s, &a);
            return;
        }
        const grid = @min(r.plain8_u1_grid[v], total_units);
        try launch.launch(r.plain8_u1_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .pdl = r.pdl }, s, &a);
    }
};

test "fitq_rf: skSmallOk matches 74-SM wave efficiency (< 90%) and large-K guard" {
    const t = std.testing;
    var dn = [_]Seg{std.mem.zeroes(Seg)};
    dn[0].n128 = 7168;
    dn[0].kt = 344;
    dn[0].acc = 0x1000;
    dn[0].cnt = 0x2000;
    dn[0].units = 112;
    try t.expect(skSmallOk(&dn, 148, 128));
    try t.expect(skSmallOk(&dn, 222, 128));

    var small_k = dn;
    small_k[0].kt = 36;
    try t.expect(!skSmallOk(&small_k, 148, 64));
    try t.expect(!skSmallOk(&small_k, 148, 128));

    var qkv = dn;
    qkv[0].n128 = 9216;
    qkv[0].kt = 112;
    qkv[0].units = 144;
    try t.expect(!skSmallOk(&qkv, 148, 64));
}

test "fitq_rf: preSkOk and preSkSplits select narrow-N large-K shapes and bounded waves" {
    const t = std.testing;
    try t.expect(preSkOk(3, 10240, 2048));
    try t.expect(preSkOk(3, 10240, 512));
    try t.expect(!preSkOk(3, 10240, 4096));
    try t.expect(!preSkOk(10, 2560, 2048));
    try t.expect(!preSkOk(3, 3072, 2048));
    try t.expectEqual(@as(u32, 3), preSkSplits(48, 74));
    try t.expectEqual(@as(u32, 6), preSkSplits(24, 74));
    try t.expectEqual(@as(u32, 8), preSkSplits(6, 74));
    try t.expectEqual(@as(u32, 2), preSkSplits(64, 74));
    try t.expectEqual(@as(u32, 1), preSkSplits(65, 74));
}

test "fitq_rf: pre8UniIndex and pre8UniShared fit 2 CTAs/SM within 99 KiB Blackwell SMEM" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, 0), pre8UniIndex(.t3p5));
    try t.expectEqual(@as(?usize, 1), pre8UniIndex(.t4));
    try t.expectEqual(@as(?usize, 2), pre8UniIndex(.t5));
    try t.expectEqual(@as(?usize, null), pre8UniIndex(.t3));
    try t.expectEqual(@as(?usize, null), pre8UniIndex(.t6));
    try t.expectEqual(@as(?usize, null), pre8UniIndex(.plain8));
    try t.expectEqual(@as(u32, 36864), pre8UniShared(0));
    try t.expectEqual(@as(u32, 38400), pre8UniShared(1));
    try t.expectEqual(@as(u32, 41472), pre8UniShared(2));
    for (0..3) |i| {
        try t.expect(pre8UniShared(i) <= 49152);
        try t.expect(2 * pre8UniShared(i) <= 101376);
    }
}
