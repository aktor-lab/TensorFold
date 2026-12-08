//! FITQ 1.0 routed experts (fitq_moe.cu, fitq_mix.cu): fixed graph-safe launch sequences for uniform and mixed layers.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const Kernels = @import("fitq.zig").Kernels;

const Matrix = host.Matrix;
const Code = host.Code;
const Error = host.Error;

pub const tile = rules.tile;
pub const quarter_tile = rules.quarter_tile;
pub const prompt_tile = rules.prompt_tile;
pub const item_tile = rules.item_tile;
pub const prompt_rows = rules.prompt_rows;
pub const item_rows = rules.item_rows;
pub const mix_max = rules.mix_max;
pub const gx_vitems = rules.gx_vitems;
pub const promptPairs = rules.promptPairs;
pub const quarterPairs = rules.quarterPairs;
pub const items = rules.items;
pub const capTileForSmem = rules.capTileForSmem;

const table_threads = 1024;
const row_threads = 256;
pub const gx_threads = 128;
pub const gx_shared = 4 * 8 * 128 * 4;
const gf_rows = 4;
pub const fed_rows = 1;
pub const gf_blocks = 12;
pub const gx_wide_threads = 256;
pub const gf8_rows = 1;
const gu8_shared = 8 * 8 * 128 * 4;
const codes = std.enums.values(Code);

pub fn gfShared(d: u32) u32 {
    return gx_shared + gf_rows * (d + 8);
}
fn gf8Shared(d: u32) u32 {
    return 8 * 8 * 128 * 4 + gf8_rows * (d + 8);
}
pub fn mixFedShared(warps: u32, d: u32) u32 {
    return warps * 8 * 128 * 4 + gf8_rows * (d + 8);
}
fn hasWide(c: Code) bool {
    return c.fq10();
}
fn hasGu8(c: Code) bool {
    return c == .t3;
}
comptime {
    std.debug.assert(fed_rows <= gf8_rows);
}

/// fitq_moe.cu's MoeW: one expert's matrix descriptors for the device kernels.
pub const W = extern struct { w: u64, srow: u64, osign: u64, g: f32, c: f32, bo: i32, pad: i32 = 0 };

/// fitq_moe.cu's MoeSide: one side (gate_up or down) of a routed layer.
pub const Side = extern struct { w: u64, n: i32, kt: i32, n128: i32, xq: u64, ldx: i32, xamax: u64, xsum: u64, out: u64, ldo: i32, acc: u64, cnt: u64, segs: u64 };

/// fitq_moe.cu's MoePlan: router plan items and optional picks for plan-inside gate_up.
pub const PlanArgs = extern struct { items: u64, counts: u64, members: u64, nitems: i32, slots: i32, experts: i32, tok: u64, sidx: u64, picks: u64 = 0, npairs: i32 = 0 };

/// fitq_grouped.cuh's GxFeed.
pub const Feed = extern struct { x: u64, ldx: i32, d: i32, rows: i32, isign: u64, sstride: i32 };

/// fitq_mix.cu's MoeMix: per-group code ids (0..7) packed into c0/c1 and per-expert group map on device.
pub const MixArgs = extern struct { of: u64, n: i32, c0: u32, c1: u32 };

comptime {
    std.debug.assert(@sizeOf(W) == 40 and @sizeOf(Side) == 96 and @sizeOf(PlanArgs) == 72 and @sizeOf(MixArgs) == 24);
    std.debug.assert(@offsetOf(Side, "xq") == 24 and @offsetOf(Side, "ldo") == 64 and @offsetOf(PlanArgs, "tok") == 40 and @offsetOf(PlanArgs, "picks") == 56);
    std.debug.assert(@offsetOf(MixArgs, "c0") == 12 and @offsetOf(MixArgs, "c1") == 16);
}

/// Convert a validated matrix descriptor into its device MoeW entry.
pub fn weight(m: Matrix) Error!W {
    const x: host.Rows = .{ .xq = 0, .ldx = host.rowPitch(m.k), .amax = 0, .sum = 0 };
    const s = try host.segment(m, x, .{ .y = 0, .ldo = m.n, .acc = 0, .cnt = 0 });
    return .{ .w = m.w, .srow = m.srow, .osign = m.osign, .g = s.g, .c = s.c, .bo = s.bo };
}

/// One matrix kind (gate_up or down) of a routed layer.
pub const Kind = struct {
    code: Code,
    n: u32,
    k: u32,
    rot_in: u32,
    signs: u64 = 0,
    sstride: u32 = 0,
    w: u64 = 0,

    pub fn exec(kd: Kind, k: *const Kernels, s: Stream, segs: u64, nseg: u32, t: usize) !void {
        if (t == tile) return k.decodeTable(s, kd.code, segs, nseg);
        const units = nseg * (host.rows128(kd.n) / 128);
        if (t == item_tile) return k.promptItems(s, kd.code, segs, nseg, units);
        if (t == quarter_tile) return k.promptQuarter(s, kd.code, segs, nseg, units);
        if (rules.preOptOn() and k.promptCompactFits()) return k.promptCompactTable(s, kd.code, segs, nseg, units);
        return k.promptTable(s, kd.code, segs, nseg, units);
    }
};

/// Uniform-code kind geometry check.
pub fn kindOf(ms: []const Matrix, signs: []const u64, shared: bool) Error!Kind {
    const kd = try kindShape(ms, signs, shared);
    for (ms) |m| if (m.code != kd.code) return error.FitqShape;
    return kd;
}

/// Shape and sign geometry check allowing per-expert mixed codes.
pub fn kindShape(ms: []const Matrix, signs: []const u64, shared: bool) Error!Kind {
    if (ms.len == 0 or signs.len != ms.len) return error.FitqShape;
    const f = ms[0];
    for (ms, signs) |m, sg| {
        if (m.n != f.n or m.k != f.k or m.rot_in != f.rot_in) return error.FitqShape;
        if ((m.rot_in > 1) != (sg != 0) or sg % 4 != 0) return error.FitqShape;
        if (shared and sg != signs[0]) return error.FitqShape;
        _ = try weight(m);
    }
    return .{ .code = f.code, .n = f.n, .k = f.k, .rot_in = f.rot_in };
}

/// Per-side mixed code groups and device expert-to-group maps.
pub const Mix = struct {
    gu: [mix_max]Code,
    ngu: u8,
    dn: [mix_max]Code,
    ndn: u8,
    gu_of: u64,
    dn_of: u64,
};

/// One layer's routed experts (uniform or mixed code per side).
pub const Layer = struct {
    experts: u32,
    gu: Kind,
    dn: Kind,
    width: u32,
    dims: u32,
    mix: ?Mix = null,
    prompt_pairs: u32 = 0,
    item_from: u32 = item_rows,
    verify_upto: u32 = rules.verify_rows,
    quarter_from: u32 = 0,
    quarter_upto: u32 = 0,
    ranks: u32 = 1,
};

/// Router plan tile selection for `rows` token rows of `slots` pairs on layer `l`.
pub fn tileFor(l: Layer, rows: usize, slots: usize) usize {
    const w3_q = l.mix != null;
    if (l.prompt_pairs == 0) {
        if (rows >= item_rows) return if (w3_q) quarter_tile else item_tile;
        return if (rows >= prompt_rows) (if (w3_q) quarter_tile else prompt_tile) else tile;
    }
    if (rows >= l.item_from) return if (w3_q) quarter_tile else item_tile;
    const pairs = rows * slots / l.ranks;
    const q_upto = if (rules.preOptOn()) @min(l.quarter_upto, rules.compact_quarter_upto) else l.quarter_upto;
    if (l.quarter_from != 0 and pairs >= @as(usize, l.quarter_from) * l.experts and pairs < @as(usize, q_upto) * l.experts) return quarter_tile;
    return if (pairs >= @as(usize, l.prompt_pairs) * l.experts) (if (w3_q) quarter_tile else prompt_tile) else tile;
}

/// True when `run()` takes the prompt scatter path that honors `Call.y_bf16` (uniform layer, non-decode/verify tile).
pub fn supportsYBf16(l: Layer, rows: usize, slots: usize, smem_optin: u32) bool {
    if (l.mix != null or rows == 0) return false;
    return capTileForSmem(tileFor(l, rows, slots), smem_optin) != tile;
}

/// Owned device tables for a routed FITQ layer.
pub const Owned = @import("fitq_moe_work.zig").Owned;

pub const Work = @import("fitq_moe_work.zig").Work;

/// Custom activation hook between gate_up and down (null selects Flash-Next fused SiLU).
pub const Act = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, s: Stream, gu: u64, out: u64, rows: u32, width: u32) anyerror!void,
};

/// Custom fused activation + rot_in producer hook writing directly into `xdn`.
pub const ActRot = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, s: Stream, gu: u64, isign: u64, sidx: u64, sstride: u32, xdn: host.Rows, rows: u32, width: u32) anyerror!void,
};

/// One routed-expert layer invocation.
pub const Call = struct { x: u64, ldx: u32, rows: u32, topk: u32, picks: u64, plan: grouped.Plan, y: u64, ldy: u32, tile: u32 = 0, act: ?Act = null, act_rot: ?ActRot = null, verify: ?bool = null, xin_ready: bool = false, softcap: ?[2]f32 = null, y_bf16: bool = false };

pub fn verifyCall(l: Layer, rows: u32, nseg: u32) bool {
    return verifyFits(l, rows, nseg) and rows <= l.verify_upto and rules.verifyCode(l.gu.code, rows, l.dims, l.width) and rules.verifyCode(l.dn.code, rows, l.dims, l.width);
}

pub fn verifyFits(l: Layer, rows: u32, nseg: u32) bool {
    return rows > host.decode_rows and rows <= rules.verify_cap and nseg <= gx_vitems and l.experts < 2048;
}

pub fn verifyFitsAt(l: Layer, rows: usize, nseg: u32) bool {
    return rows <= rules.verify_cap and verifyFits(l, @intCast(rows), nseg);
}

pub const Experts = struct {
    mod: Module,
    mix_mod: Module,
    table_fn: Function,
    act_fn: Function,
    out_fn: Function,
    out_bf16_fn: Function,
    split_fn: Function,
    mix10_fns: [2]Function,
    mix10_occ: [2]u32,
    mix10_p_fn: Function,
    mix10_p_occ: u32,
    mix10f_fns: [2]Function,
    mix10f_occ: [2]u32,
    mix10df_fn: Function,
    mix10df_occ: u32,
    mix10df_pipe_fn: Function,
    mix10df_pipe_occ: u32,
    mix10df_sc_fn: Function,
    mix10df_sc_occ: u32,
    mix10v_fns: [2]Function,
    mix10v_occ: [2]u32,
    mix_plan_fn: Function,
    mix_selfplan_fn: Function,
    mix_tables_fn: Function,
    pre_tables_fn: Function,
    pre_tables_split_fn: Function,
    mix10_l3_fns: [2]Function,
    mix10_l3_occ: [2]u32,
    mix10_lean_fns: [2]Function,
    u1: @import("fitq_moe_mix.zig").U1Fns,
    gu_fns: [codes.len]Function,
    dn_fns: [codes.len]Function,
    gu_occ: [codes.len]u32,
    dn_occ: [codes.len]u32,
    guf_fns: [codes.len]Function,
    dnf_fns: [codes.len]Function,
    guf_occ: [codes.len]u32,
    dnf_occ: [codes.len]u32,
    v_fns: [codes.len][2]Function,
    v_occ: [codes.len][2]u32,
    vp_fns: [2]Function,
    vp_occ: [2]u32,
    guf8_fns: [codes.len]?Function,
    guf8_occ: [codes.len]u32,
    gu8_fns: [codes.len]?Function,

    pub fn load(d: *const Driver) !Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.fitq_moe);
        errdefer mod.unload();
        var mix_mod = try Module.load(d, kernels.fitq_mix);
        errdefer mix_mod.unload();
        var e: Experts = .{
            .mod = mod,
            .mix_mod = mix_mod,
            .table_fn = try mod.function("tf_fitq_moe_table"),
            .act_fn = try mod.function("tf_fitq_moe_act"),
            .out_fn = try mod.function("tf_fitq_moe_out"),
            .out_bf16_fn = try mod.function("tf_fitq_moe_out_bf16"),
            .split_fn = try mod.function("tf_fitq_moe_split"),
            .mix10_fns = .{ try mix_mod.function("tf_fitq_moe_gum10"), try mix_mod.function("tf_fitq_moe_dnm10") },
            .mix10_occ = undefined,
            .mix10_p_fn = try mix_mod.function("tf_fitq_moe_gum10_p"),
            .mix10_p_occ = undefined,
            .mix10f_fns = .{ try mix_mod.function("tf_fitq_moe_gumf10_f512"), try mix_mod.function("tf_fitq_moe_gum810_f512") },
            .mix10f_occ = undefined,
            .mix10df_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128"),
            .mix10df_occ = undefined,
            .mix10df_pipe_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128_p"),
            .mix10df_pipe_occ = undefined,
            .mix10df_sc_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128_sc"),
            .mix10df_sc_occ = undefined,
            .mix10v_fns = .{ try mix_mod.function("tf_fitq_moe_guvm10"), try mix_mod.function("tf_fitq_moe_dnvm10") },
            .mix10v_occ = undefined,
            .mix_plan_fn = try mix_mod.function("tf_fitq_moe_mix_plan"),
            .mix_selfplan_fn = try mix_mod.function("tf_fitq_moe_mix_selfplan"),
            .mix_tables_fn = try mix_mod.function("tf_fitq_moe_mix_tables"),
            .pre_tables_fn = try mix_mod.function("tf_fitq_moe_pre_tables"),
            .pre_tables_split_fn = try mix_mod.function("tf_fitq_moe_pre_tables_split"),
            .mix10_l3_fns = .{ try mix_mod.function("tf_fitq_moe_gum10_l3"), try mix_mod.function("tf_fitq_moe_dnm10_l3") },
            .mix10_l3_occ = undefined,
            .mix10_lean_fns = .{ try mix_mod.function("tf_fitq_moe_gu10_l3"), try mix_mod.function("tf_fitq_moe_dn10_l3") },
            .u1 = try @import("fitq_moe_mix.zig").U1Fns.load(mix_mod),
            .gu_fns = undefined,
            .dn_fns = undefined,
            .gu_occ = undefined,
            .dn_occ = undefined,
            .guf_fns = undefined,
            .dnf_fns = undefined,
            .guf_occ = undefined,
            .dnf_occ = undefined,
            .v_fns = undefined,
            .v_occ = undefined,
            .vp_fns = .{ try mod.function("tf_fitq_moe_guvp_plain8"), try mod.function("tf_fitq_moe_dnvp_plain8") },
            .vp_occ = undefined,
            .guf8_fns = @splat(null),
            .guf8_occ = @splat(1),
            .gu8_fns = @splat(null),
        };
        e.vp_occ = .{ @max(try e.vp_fns[0].occupancy(gx_threads, gx_shared), 1), @max(try e.vp_fns[1].occupancy(gx_threads, gx_shared), 1) };
        for (&e.mix10_occ, e.mix10_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        e.mix10_p_occ = @max(try e.mix10_p_fn.occupancy(gx_threads, gx_shared), 1);
        for (&e.mix10f_occ, e.mix10f_fns, [2]u32{ gx_threads, gx_wide_threads }) |*o, f, t| o.* = @max(try f.occupancy(t, mixFedShared(t / 32, 8 * 512)), 1);
        e.mix10df_occ = @max(try e.mix10df_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        e.mix10df_pipe_occ = @max(try e.mix10df_pipe_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        e.mix10df_sc_occ = @max(try e.mix10df_sc_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        for (&e.mix10v_occ, e.mix10v_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        for (&e.mix10_l3_occ, e.mix10_l3_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        inline for (codes, 0..) |c, ci| {
            e.gu_fns[ci] = try mod.function("tf_fitq_moe_gu_" ++ @tagName(c));
            e.dn_fns[ci] = try mod.function("tf_fitq_moe_dn_" ++ @tagName(c));
            e.gu_occ[ci] = @max(try e.gu_fns[ci].occupancy(gx_threads, gx_shared), 1);
            e.dn_occ[ci] = @max(try e.dn_fns[ci].occupancy(gx_threads, gx_shared), 1);
            e.guf_fns[ci] = try mod.function("tf_fitq_moe_gu_" ++ @tagName(c) ++ "_f512");
            e.dnf_fns[ci] = try mod.function("tf_fitq_moe_dn_" ++ @tagName(c) ++ "_f128");
            e.guf_occ[ci] = @max(try e.guf_fns[ci].occupancy(gx_threads, gfShared(8 * 512)), 1);
            e.dnf_occ[ci] = @max(try e.dnf_fns[ci].occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
            e.v_fns[ci] = .{ try mod.function("tf_fitq_moe_guv_" ++ @tagName(c)), try mod.function("tf_fitq_moe_dnv_" ++ @tagName(c)) };
            e.v_occ[ci] = .{ @max(try e.v_fns[ci][0].occupancy(gx_threads, gx_shared), 1), @max(try e.v_fns[ci][1].occupancy(gx_threads, gx_shared), 1) };
            if (comptime hasWide(c)) {
                const f = try mod.function("tf_fitq_moe_gu8_" ++ @tagName(c) ++ "_f512");
                e.guf8_fns[ci] = f;
                e.guf8_occ[ci] = @max(try f.occupancy(gx_wide_threads, gf8Shared(8 * 512)), 1);
            }
            if (comptime hasGu8(c)) e.gu8_fns[ci] = try mod.function("tf_fitq_moe_gu8_" ++ @tagName(c));
        }
        return e;
    }

    pub fn unload(e: *Experts) void {
        e.mix_mod.unload();
        e.mod.unload();
    }

    pub fn gateUp(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, gu: Side) !void {
        const ci = @intFromEnum(code);
        if (e.gu8_fns[ci]) |w| {
            const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(gu.n128, 128)));
            if (p.picks != 0 and p.npairs <= p.slots and units <= k.sms) {
                var a8: launch.Args = .{};
                a8.add(p);
                a8.add(gu);
                return launch.launch(w, .{ .grid = .{ .x = k.sms, .y = 1, .z = 1 }, .block = .{ .x = gx_wide_threads }, .shared = gu8_shared }, s, &a8);
            }
        }
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        try launch.launch(e.gu_fns[ci], .{ .grid = .{ .x = k.sms * e.gu_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn down(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, dn: Side, y: u64, ldy: u32) !void {
        if (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
        const ci = @intFromEnum(code);
        var a: launch.Args = .{};
        a.add(p);
        a.add(dn);
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        try launch.launch(e.dn_fns[ci], .{ .grid = .{ .x = k.sms * e.dn_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn gateUpFed(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, gu: Side, f: Feed) !void {
        const ci = @intFromEnum(code);
        if (e.guf8_fns[ci]) |w| {
            const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(gu.n128, 128)));
            const ctas = k.sms * e.guf8_occ[ci];
            if (f.rows <= gf8_rows and units <= ctas) {
                var a8: launch.Args = .{};
                a8.add(p);
                a8.add(gu);
                a8.add(f);
                return launch.launch(w, .{ .grid = .{ .x = ctas, .y = 1, .z = 1 }, .block = .{ .x = gx_wide_threads }, .shared = gf8Shared(@intCast(f.d)) }, s, &a8);
            }
        }
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        a.add(f);
        try launch.launch(e.guf_fns[ci], .{ .grid = .{ .x = k.sms * e.guf_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gfShared(@intCast(f.d)) }, s, &a);
    }

    pub fn downFed(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, dn: Side, y: u64, ldy: u32, f: Feed) !void {
        if (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
        const ci = @intFromEnum(code);
        var a: launch.Args = .{};
        a.add(p);
        a.add(dn);
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        a.add(f);
        try launch.launch(e.dnf_fns[ci], .{ .grid = .{ .x = k.sms * e.dnf_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gfShared(@intCast(f.d)) }, s, &a);
    }

    pub fn verify(e: *const Experts, k: *const Kernels, s: Stream, code: Code, pipe: bool, p: PlanArgs, side_: Side, down_: bool, y: u64, ldy: u32) !void {
        const ci = @intFromEnum(code);
        if (pipe and code != .plain8) return error.FitqShape;
        const v = if (pipe) e.vp_fns else e.v_fns[ci];
        const occ = if (pipe) e.vp_occ else e.v_occ[ci];
        if (down_ and (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(side_.n)))) return error.FitqShape;
        const j: usize = @intFromBool(down_);
        var a: launch.Args = .{};
        a.add(p);
        a.add(side_);
        if (down_) {
            a.add(y);
            a.add(@as(i32, @intCast(ldy)));
        }
        try launch.launch(v[j], .{ .grid = .{ .x = k.sms * occ[j], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn table(e: *const Experts, s: Stream, p: PlanArgs, gu: Side, dn: Side) !void {
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        a.add(dn);
        try launch.launch(e.table_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = table_threads } }, s, &a);
    }

    pub fn act(e: *const Experts, s: Stream, h: u64, ldh: u32, width: u32, out: u64, ldo: u32, rows: u32) !void {
        if (rows == 0) return;
        if (width % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < 2 * width or out % 8 != 0 or ldo % 4 != 0 or ldo < width) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(width)));
        a.add(out);
        a.add(@as(i32, @intCast(ldo)));
        try launch.launch(e.act_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = row_threads } }, s, &a);
    }

    pub fn split(e: *const Experts, s: Stream, p: PlanArgs, m: Mix, w: *const Work) !void {
        var a: launch.Args = .{};
        a.add(p);
        a.add(m.gu_of);
        a.add(@as(i32, m.ngu));
        a.add(m.dn_of);
        a.add(@as(i32, m.ndn));
        a.add(w.mixItems(false, 0));
        a.add(w.mixCounts(false, 0));
        a.add(@as(i32, @intCast(w.nseg)));
        try launch.launch(e.split_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, s, &a);
    }

    pub fn scatter(e: *const Experts, s: Stream, h: u64, ldh: u32, d: u32, members: u64, picks: u64, experts: u32, y: u64, ldy: u32, rows: u32) !void {
        if (rows == 0) return;
        if (d % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < d or y % 16 != 0 or ldy % 4 != 0 or ldy < d or members % 4 != 0 or picks % 4 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(d)));
        a.add(members);
        a.add(picks);
        a.add(@as(i32, @intCast(experts)));
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        try launch.launch(e.out_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = row_threads } }, s, &a);
    }

    pub fn scatterBf16(e: *const Experts, s: Stream, h: u64, ldh: u32, d: u32, members: u64, picks: u64, experts: u32, y: u64, ldy: u32, rows: u32) !void {
        if (rows == 0) return;
        if (d % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < d or y % 8 != 0 or ldy % 4 != 0 or ldy < d or members % 4 != 0 or picks % 4 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(d)));
        a.add(members);
        a.add(picks);
        a.add(@as(i32, @intCast(experts)));
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        try launch.launch(e.out_bf16_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = row_threads } }, s, &a);
    }

    /// Execute one routed FITQ MoE layer (uniform or mixed code per side).
    pub fn run(e: *const Experts, k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call) !void {
        if (c.rows == 0) return;
        if (c.rows > w.cap or c.topk == 0 or c.topk >= w.slots or l.experts == 0 or l.experts > w.experts or l.width != w.width or l.dims != w.dims) return error.FitqShape;
        if (l.mix) |m| return @import("fitq_moe_mix.zig").runMixed(e, k, s, l, m, w, c);
        const routed = c.rows * c.topk;
        const t = capTileForSmem(callTile(l, c, w.slots), k.smem_optin);
        if (t != tile and t != quarter_tile and t != prompt_tile and t != item_tile) return error.FitqShape;
        const nseg: u32 = @intCast(grouped.maxItems(c.rows * w.slots, l.experts + 1, t));
        if (w.nseg != 0 and nseg > w.nseg) return error.FitqShape;
        const small = t == tile and decodeCall(l, c.rows, w.slots);
        const ver = t == tile and verifyFits(l, c.rows, nseg) and (c.verify orelse verifyCall(l, c.rows, nseg));
        if (c.y_bf16 and (small or ver)) return error.FitqShape;
        const pipe_gu = ver and rules.verifyPipe(l.gu.code, c.rows, l.dims);
        const pipe_dn = ver and rules.verifyPipe(l.dn.code, c.rows, l.dims);
        const xin = inRows(l, w);
        const xdn: host.Rows = .{ .xq = w.at(.xdn), .ldx = host.rowPitch(l.width), .amax = w.at(.amax_dn), .sum = w.at(.sum_dn) };
        const p: PlanArgs = .{ .items = c.plan.items, .counts = c.plan.counts, .members = c.plan.members, .nitems = @intCast(nseg), .slots = @intCast(w.slots), .experts = @intCast(l.experts), .tok = w.at(.tok), .sidx = w.at(.sidx) };
        var gu = side(l.gu, xin, w.at(.hgu), 2 * l.width, w, .segs_gu);
        gu.acc = w.at(.ks_acc);
        gu.cnt = w.at(.ks_cnt);
        var dn = side(l.dn, xdn, w.at(.hdn), l.dims, w, .segs_dn);
        dn.acc = w.at(.ks_acc);
        dn.cnt = w.at(.ks_cnt);
        var pg = p;
        if (small and plansItself(l, c.rows, w.slots)) {
            pg.picks = c.picks;
            pg.npairs = @intCast(c.rows * w.slots);
        }
        if (small and c.rows == 1 and pg.picks != 0) {
            return @import("fitq_moe_mix.zig").runU1(e, k, s, l, null, w, c, pg, gu, dn, xin, xdn, fed(l, c));
        }
        if (small and fed(l, c)) {
            try e.gateUpFed(k, s, l.gu.code, pg, gu, .{ .x = c.x, .ldx = @intCast(c.ldx), .d = @intCast(l.dims), .rows = @intCast(c.rows), .isign = l.gu.signs, .sstride = 0 });
            if (c.act == null) return e.downFed(k, s, l.dn.code, p, dn, c.y, c.ldy, .{ .x = w.at(.hgu), .ldx = @intCast(2 * l.width), .d = @intCast(l.width), .rows = @intCast(c.rows), .isign = l.dn.signs, .sstride = @intCast(l.dn.sstride) });
        } else {
            if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, c.rows, 0);
            if (small) {
                try e.gateUp(k, s, l.gu.code, pg, gu);
            } else if (ver) {
                try e.verify(k, s, l.gu.code, pipe_gu, p, gu, false, 0, 0);
            } else {
                try e.table(s, p, gu, dn);
                const use_uni_w3 = t == prompt_tile and rules.preOptOn() and k.promptCompactFits();
                const gu_done = use_uni_w3 and try k.p5k.rfk.tryLaunchPre8Uni(s, l.gu.code, w.at(.segs_gu), c.plan.counts, nseg, @divExact(@as(u32, @intCast(gu.n128)), 128), 0, 0, 0, 0);
                if (!gu_done) try l.gu.exec(k, s, w.at(.segs_gu), nseg, t);
            }
        }
        try e.runAct(k, s, l, w, c, xdn);
        if (small) return e.down(k, s, l.dn.code, p, dn, c.y, c.ldy);
        if (ver) return e.verify(k, s, l.dn.code, pipe_dn, p, dn, true, c.y, c.ldy);
        const use_uni_w3 = t == prompt_tile and rules.preOptOn() and k.promptCompactFits();
        const fuse_out = use_uni_w3 and c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims;
        const dn_done = use_uni_w3 and try k.p5k.rfk.tryLaunchPre8UniMode(s, l.dn.code, w.at(.segs_dn), c.plan.counts, nseg, @divExact(@as(u32, @intCast(dn.n128)), 128), if (fuse_out) c.y else 0, c.ldy, c.plan.members, w.at(.hdn), c.y_bf16);
        if (!dn_done) try l.dn.exec(k, s, w.at(.segs_dn), nseg, t);
        if (!(dn_done and fuse_out)) {
            if (c.y_bf16) {
                try e.scatterBf16(s, w.at(.hdn), l.dims, l.dims, c.plan.members, c.picks, l.experts, c.y, c.ldy, routed);
            } else {
                try e.scatter(s, w.at(.hdn), l.dims, l.dims, c.plan.members, c.picks, l.experts, c.y, c.ldy, routed);
            }
        }
    }

    pub fn runAct(e: *const Experts, k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call, xdn: host.Rows) !void {
        const routed = c.rows * c.topk;
        const sidx: u64 = if (l.dn.signs != 0) w.at(.sidx) else 0;
        if (c.act_rot) |ar| {
            return ar.f(ar.ctx, s, w.at(.hgu), l.dn.signs, sidx, l.dn.sstride, xdn, routed, l.width);
        }
        if (c.act) |a| {
            try a.f(a.ctx, s, w.at(.hgu), w.at(.act), routed, l.width);
            try k.produce(s, w.at(.act), l.width, l.width, l.dn.rot_in, l.dn.signs, sidx, l.dn.sstride, xdn, routed, 0);
        } else if (k.fused.moeFunction(l.width, l.dn.rot_in) != null) {
            try k.fused.moeAct(s, w.at(.hgu), 2 * l.width, l.width, w.at(.act), l.width, routed, sidx, l.dn.sstride, .{ .rot_in = l.dn.rot_in, .signs = l.dn.signs, .x = xdn });
        } else {
            try e.act(s, w.at(.hgu), 2 * l.width, l.width, w.at(.act), l.width, routed);
            try k.produce(s, w.at(.act), l.width, l.width, l.dn.rot_in, l.dn.signs, sidx, l.dn.sstride, xdn, routed, 0);
        }
    }

    pub fn producesInput(l: Layer, w: *const Work, c: Call) bool {
        const small = if (l.mix) |m| mixedCall(l, m, c.rows, w.slots) else decodeCall(l, c.rows, w.slots);
        const u1_q4 = c.rows == 1 and plansItself(l, c.rows, w.slots) and c.picks != 0 and fedU1Q4(l, c);
        return !(callTile(l, c, w.slots) == tile and small and (fed(l, c) or u1_q4));
    }

    pub fn produceInput(k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call) !void {
        if (c.rows == 0 or c.rows > w.cap or l.dims != w.dims or !producesInput(l, w, c)) return error.FitqShape;
        try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, inRows(l, w), c.rows, 0);
    }

    pub fn decodeSize(l: Layer, rows: usize) bool {
        const wide = l.gu.code.words() >= 48 or l.dn.code.words() >= 48;
        return !(wide and rows >= 2 and l.dims >= 4096);
    }
};

pub fn callTile(l: Layer, c: Call, slots: usize) usize {
    return if (c.tile != 0) c.tile else tileFor(l, c.rows, slots);
}

pub fn inRows(l: Layer, w: *const Work) host.Rows {
    return .{ .xq = w.at(.xin), .ldx = host.rowPitch(l.dims), .amax = w.at(.amax_in), .sum = w.at(.sum_in) };
}

pub fn fed(l: Layer, c: Call) bool {
    return c.rows <= fed_rows and l.gu.rot_in == 512 and l.dn.rot_in == 128 and
        l.dims % 512 == 0 and l.dims / 512 <= gf_blocks and l.width % 128 == 0 and l.width / 128 <= gf_blocks and
        l.dims % 64 == 0 and l.width % 64 == 0 and c.x % 8 == 0 and c.ldx % 4 == 0 and (c.act == null or l.gu.code != .t3);
}

/// Inline rot_2048/512 eligibility for 1-row u1 routed MoE (.qwen4_moe: dims=2048, width=512).
pub fn fedU1Q4(l: Layer, c: Call) bool {
    return c.rows == 1 and l.gu.rot_in == 2048 and l.dims == 2048 and l.dn.rot_in == 512 and l.width == 512 and
        c.act == null and c.act_rot == null and c.softcap == null and c.x % 16 == 0 and c.ldx % 8 == 0;
}

pub fn decodeCall(l: Layer, rows: usize, slots: usize) bool {
    return rows <= host.decode_rows and items(rows, slots, l.experts) <= rules.gx_items and Experts.decodeSize(l, rows);
}

pub fn mixedCall(l: Layer, m: Mix, rows: usize, slots: usize) bool {
    var wide = false;
    for (m.gu[0..m.ngu]) |cd| wide = wide or cd.words() >= 48;
    for (m.dn[0..m.ndn]) |cd| wide = wide or cd.words() >= 48;
    return rows <= host.decode_rows and items(rows, slots, l.experts) <= rules.gx_items and !(wide and rows >= 2 and l.dims >= 4096);
}

pub fn selfplanOn() bool {
    return rules.moeSelfplanOn();
}

pub fn plansItself(l: Layer, rows: usize, slots: usize) bool {
    const cap = if (l.mix != null and rules.moePipeOn() and !rules.p5On()) rules.plan_pairs else rules.planPairs();
    if (rows * slots > cap) return false;
    if (l.mix) |m| return mixedCall(l, m, rows, slots);
    return decodeCall(l, rows, slots);
}

pub fn side(kd: Kind, x: host.Rows, out: u64, ldo: u32, w: *const Work, segs: Work.Part) Side {
    const kt: i32 = @intCast((kd.k + 63) / 64);
    return .{ .w = kd.w, .n = @intCast(kd.n), .kt = kt, .n128 = @intCast(host.rows128(kd.n)), .xq = x.xq, .ldx = @intCast(x.ldx), .xamax = x.amax, .xsum = x.sum, .out = out, .ldo = @intCast(ldo), .acc = w.buf.ptr, .cnt = w.buf.ptr, .segs = w.at(segs) };
}

test {
    _ = @import("fitq_moe_test.zig");
}
