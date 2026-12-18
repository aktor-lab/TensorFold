//! Native opt-in CUDA FITQ 1.0 drafter loader and dense projection planner for DFly2-QSA (`plain8`, `t6`, `t4`).
//! Preserves exact BF16 Gemma (+1.0) RMSNorms in FP32, exact non-norm `mtp_fusion.gate` and `confidence_head`,
//! zero persistent drafter KV (`0 B`), and unsplit concatenated `[h_norm, e_norm]` HiddenStatesCorrection
//! projections so `K = 4096` matrices with `rot_in = 4096` execute without invalid column splitting.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg_mod = @import("dfly2_qsa_config.zig");
const load_mod = @import("dfly2_qsa_load.zig");
const read_mod = @import("dfly2_qsa_fitq_read.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const DeviceBuffer = cuda.DeviceBuffer;

pub const LinearCode = read_mod.LinearCode;
pub const ValidationSummary = read_mod.ValidationSummary;

/// Stacked same-input FITQ 1.0 linear matrices writing contiguous columns of one bf16 output tensor.
pub const FitqLin = struct {
    ms: [fd.most]fd.Mat = undefined,
    col: [fd.most]u32 = undefined,
    count: u8 = 0,
    n: usize = 0,
    k: usize = 0,

    pub fn push(f: *FitqLin, mat: fd.Mat) !void {
        if (f.count == fd.most) return error.DFly2QSALayoutOverflow;
        if (f.count == 0) {
            f.k = mat.m.k;
        } else if (mat.m.k != f.k) {
            return error.DFly2QSABadTensorShape;
        }
        f.ms[f.count] = mat;
        f.col[f.count] = @intCast(f.n);
        f.count += 1;
        f.n += mat.m.n;
    }

    /// Build a `cuda.fitq.dense.Call` targeting `out` (bf16 rows, stride `f.n`) with `max_rows` cap.
    pub fn call(f: FitqLin, out: u64, max_rows: u32) !fd.Call {
        var c: fd.Call = .{ .max_rows = max_rows };
        for (f.ms[0..f.count], f.col[0..f.count]) |mat, col| {
            try c.add(mat, out + @as(u64, col) * 2, @intCast(f.n));
        }
        return c;
    }
};

/// Owned GPU state for an opt-in FITQ 1.0 DFly2-QSA drafter.
pub const FitqState = struct {
    gpa: std.mem.Allocator,
    /// Borrowed from the served FITQ target engine when available (avoids duplicate 12 MiB `r.sk` + 5 fatbins).
    borrowed_fk: ?*const fq.Kernels = null,
    /// Standalone FITQ kernels loaded only when `borrowed_fk` is null.
    owned_fk: ?fq.Kernels = null,
    /// Repacked tiles, FP16 `s_row`, deduplicated `sign_in`, and `vsum` device buffers.
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    /// Planned dense projection tables and scratch (`work`, optional `once`), initialized by `planKit`.
    kit: ?fd.Kit = null,
    code: LinearCode,
    summary: ValidationSummary,
    /// Verified FITQ 1.0 `meta.weights_sha256` digest of the loaded drafter file.
    weights_sha256: [32]u8 = @splat(0),
    /// Exact resolved `.fitq` file path opened for execution proof logs (owned, freed on `deinit`).
    resolved_path: []u8 = &.{},
    /// Exact sum of device bytes allocated across `buffers` (repacked tiles + scales + signs + vsum).
    device_weight_bytes: u64 = 0,

    pub fn kernels(s: *const FitqState) *const fq.Kernels {
        return if (s.borrowed_fk) |bk| bk else &s.owned_fk.?;
    }

    pub fn denseKitBytes(s: *const FitqState) u64 {
        const k = s.kit orelse return 0;
        var n: u64 = 0;
        if (k.work) |b| n += @intCast(b.len);
        if (k.once) |b| n += @intCast(b.len);
        return n;
    }

    pub fn deinit(s: *FitqState) void {
        if (s.resolved_path.len > 0) s.gpa.free(s.resolved_path);
        if (s.kit) |*k| k.deinit();
        for (s.buffers.items) |*b| b.free();
        s.buffers.deinit(s.gpa);
        if (s.owned_fk) |*fk| fk.unload();
        s.gpa.destroy(s);
    }
};

fn cudaCodeOf(c: LinearCode) fq.Code {
    return switch (c) {
        .plain8 => .plain8,
        .t6 => .t6,
        .t4 => .t4,
    };
}

fn geometryFromConfig(cfg: cfg_mod.Config) read_mod.Geometry {
    return .{
        .hidden = cfg.hidden,
        .intermediate = cfg.intermediate,
        .layers = cfg.layers,
        .heads = cfg.heads,
        .kv_heads = cfg.kv_heads,
        .head_dim = cfg.head_dim,
        .hc_intermediate = cfg.hidden_correction_intermediate_size,
        .use_output_gate = cfg.use_output_gate,
    };
}

fn layerName(b: *[96]u8, li: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ li, suffix });
}

const Uploader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    fk: *const fq.Kernels,
    f: *const core.fitq.File,
    exact_buf: *DeviceBuffer,
    exact_bump: load_mod.Bump,
    buffers: *std.ArrayList(DeviceBuffer),
    device_weight_bytes: *u64,
    stage: ?DeviceBuffer = null,
    ones: ?DeviceBuffer = null,
    signs: std.StringHashMapUnmanaged(u64) = .empty,

    fn deinit(u: *Uploader) void {
        if (u.ones) |*b| b.free();
        if (u.stage) |*b| b.free();
        u.signs.deinit(u.gpa);
    }

    fn allocExact(u: *Uploader, bytes: u64) !u64 {
        const off = try u.exact_bump.take(bytes);
        return u.exact_buf.ptr + off;
    }

    fn uploadRawBf16(u: *Uploader, name: []const u8) !u64 {
        const r = try u.f.index.lookup(name, null) orelse return error.DFly2QSAFitqMissingTensor;
        if (r.kind != .exact or r.dtype != .bf16) return error.DFly2QSAFitqNotBf16;
        const dst = try u.allocExact(@intCast(r.parts.data.len));
        try u.exact_buf.upload(@intCast(dst - u.exact_buf.ptr), r.parts.data);
        return dst;
    }

    fn uploadNormF32(u: *Uploader, name: []const u8, add_one: bool) !u64 {
        const r = try u.f.index.lookup(name, null) orelse return error.DFly2QSAFitqMissingTensor;
        const vals = try read_mod.decodeExactBf16ToF32(u.gpa, r, add_one);
        defer u.gpa.free(vals);
        const bytes = std.mem.sliceAsBytes(vals);
        const dst = try u.allocExact(@intCast(bytes.len));
        try u.exact_buf.upload(@intCast(dst - u.exact_buf.ptr), bytes);
        return dst;
    }

    fn readScalarF32(u: *Uploader, name: []const u8) !f32 {
        const r = try u.f.index.lookup(name, null) orelse return error.DFly2QSAFitqMissingTensor;
        const vals = try read_mod.decodeExactBf16ToF32(u.gpa, r, false);
        defer u.gpa.free(vals);
        if (vals.len != 1) return error.DFly2QSAFitqBadShape;
        return vals[0];
    }

    fn allocDev(u: *Uploader, len: usize) !u64 {
        const aligned = std.mem.alignForward(usize, @max(len, 1), 256);
        var b = try DeviceBuffer.alloc(u.d, aligned);
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        u.device_weight_bytes.* += @intCast(b.len);
        return b.ptr;
    }

    fn uploadDevBytes(u: *Uploader, bytes: []const u8) !u64 {
        const aligned = std.mem.alignForward(usize, @max(bytes.len, 1), 256);
        var b = try DeviceBuffer.alloc(u.d, aligned);
        errdefer b.free();
        if (bytes.len > 0) try b.upload(0, bytes);
        try u.buffers.append(u.gpa, b);
        u.device_weight_bytes.* += @intCast(b.len);
        return b.ptr;
    }

    fn uploadSign(u: *Uploader, name: []const u8, k: usize, rot_in: usize) !u64 {
        if (u.signs.get(name)) |ptr| return ptr;
        const sr = try u.f.index.lookup(name, null) orelse return error.DFly2QSAFitqBadSigns;
        if (sr.kind != .signs or sr.n != k or sr.block != rot_in) return error.DFly2QSAFitqBadSigns;
        const ptr = try u.uploadDevBytes(sr.parts.bits);
        try u.signs.put(u.gpa, name, ptr);
        return ptr;
    }

    fn uploadMatrix(u: *Uploader, name: []const u8, n: usize, k: usize, expected_code: LinearCode) !fd.Mat {
        const r = try u.f.index.lookup(name, null) orelse return error.DFly2QSAFitqMissingTensor;
        if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DFly2QSAFitqBadShape;
        if (r.rot_out != 1 or r.parts.out_signs.len != 0) return error.DFly2QSAFitqBadRotation;

        const code = cudaCodeOf(expected_code);
        const n32: u32 = @intCast(n);
        const k32: u32 = @intCast(k);
        const src = if (expected_code == .plain8) r.parts.u8 else r.parts.streams;
        const need = try fq.layout(code, n32, k32);

        if (u.stage == null or u.stage.?.len < src.len) {
            if (u.stage) |*old| old.free();
            u.stage = try DeviceBuffer.alloc(u.d, std.mem.alignForward(usize, @max(src.len, 1), 256));
        }
        try u.stage.?.upload(0, src);
        const w_ptr = try u.allocDev(need);
        try u.fk.repack(u.stream, code, u.stage.?.ptr, n32, k32, w_ptr);
        try u.stream.synchronize();

        const srow_ptr = try u.uploadDevBytes(r.parts.s_row);
        const isign_ptr: u64 = if (r.sign_in) |sn|
            try u.uploadSign(sn, k, r.rot_in)
        else blk: {
            if (r.rot_in > 1) return error.DFly2QSAFitqBadSigns;
            break :blk 0;
        };

        var m: fq.Matrix = .{
            .code = code,
            .w = w_ptr,
            .n = n32,
            .k = k32,
            .srow = srow_ptr,
            .osign = 0,
            .rot_in = @intCast(r.rot_in),
            .rot_out = 1,
            .unit = if (expected_code == .plain8) 1.0 else r.unit,
        };
        if (code.hasVsum()) {
            const pitch = fq.rowPitch(k32);
            if (u.ones == null or u.ones.?.len < pitch) {
                if (u.ones) |*old| old.free();
                u.ones = try DeviceBuffer.alloc(u.d, std.mem.alignForward(usize, @max(pitch, 1), 256));
                try u.ones.?.fill8(1, u.stream.handle);
            }
            const vsum_ptr = try u.allocDev(@as(usize, fq.host.rows128(n32)) * 4);
            try fd.rowSumsInto(u.stream, u.fk, u.ones.?.ptr, m, vsum_ptr);
            try u.stream.synchronize();
            m.vsum = vsum_ptr;
        }
        return .{ .m = m, .isign = isign_ptr };
    }

    fn uploadStack(u: *Uploader, names: []const []const u8, rows: []const usize, k: usize, expected_code: LinearCode) !FitqLin {
        var lin: FitqLin = .{ .k = k };
        for (names, rows) |name, r| {
            try lin.push(try u.uploadMatrix(name, r, k, expected_code));
        }
        return lin;
    }
};

/// Load, strictly validate, and upload an opt-in FITQ 1.0 DFly2-QSA drafter (`plain8`, `t6`, or `t4`).
/// Every validation check runs fail-closed BEFORE any GPU weight allocation.
pub fn loadWeights(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    dir: []const u8,
    cfg: cfg_mod.Config,
    target: ?core.fitq.Target,
    target_fk: ?*const fq.Kernels,
) !load_mod.Weights {
    var f = try core.fitq.File.open(gpa, io, dir, .{ .records = .home, .every = true });
    defer f.close(io);

    const geom = geometryFromConfig(cfg);
    const summary = try read_mod.validateFile(gpa, &f, geom, target);
    const code = summary.linear_code;

    const fs = try gpa.create(FitqState);
    fs.* = .{
        .gpa = gpa,
        .borrowed_fk = target_fk,
        .owned_fk = if (target_fk == null) fq.Kernels.load(d) catch |err| {
            gpa.destroy(fs);
            return err;
        } else null,
        .code = code,
        .summary = summary,
        .weights_sha256 = f.weights_sha256,
    };
    errdefer fs.deinit();
    fs.resolved_path = try gpa.dupe(u8, f.base.path);

    var exact_buf = try DeviceBuffer.alloc(d, @intCast(try load_mod.deviceExactBytesChecked(cfg)));
    errdefer exact_buf.free();

    var up: Uploader = .{
        .gpa = gpa,
        .d = d,
        .stream = stream,
        .fk = fs.kernels(),
        .f = &f,
        .exact_buf = &exact_buf,
        .exact_bump = .{ .cap = @intCast(exact_buf.len) },
        .buffers = &fs.buffers,
        .device_weight_bytes = &fs.device_weight_bytes,
    };
    defer up.deinit();

    const h: usize = cfg.hidden;
    const inter: usize = cfg.intermediate;
    const hc_i: usize = cfg.hidden_correction_intermediate_size;
    const qw: usize = cfg.queryWidth();
    const kvw: usize = cfg.kvWidth();

    var out: load_mod.Weights = undefined;
    out.buf = exact_buf;
    out.fitq = fs;
    out.enorm = try up.uploadNormF32("mtp_fusion.enorm.weight", true);
    out.hnorm = try up.uploadNormF32("mtp_fusion.hnorm.weight", true);
    out.eh_proj = .{ .fitq = try up.uploadStack(&.{"mtp_fusion.eh_proj.weight"}, &.{h}, 2 * h, code) };
    out.fusion_gate = try up.uploadRawBf16("mtp_fusion.gate");
    out.final_norm = try up.uploadNormF32("norm.weight", true);

    // Confidence head (D0c): weight [1, 2048] FP32 (NOT +1.0) + scalar bias FP32.
    out.conf_w = try up.uploadNormF32("confidence_head.proj.weight", false);
    out.conf_b = try up.readScalarF32("confidence_head.proj.bias");

    var nb: [3][96]u8 = undefined;
    for (&out.layers, 0..) |*lw, li| {
        lw.in_norm = try up.uploadNormF32(try layerName(&nb[0], li, "input_layernorm.weight"), true);
        lw.post_norm = try up.uploadNormF32(try layerName(&nb[0], li, "post_attention_layernorm.weight"), true);
        lw.q_norm = try up.uploadNormF32(try layerName(&nb[0], li, "self_attn.q_norm.weight"), true);
        lw.k_norm = try up.uploadNormF32(try layerName(&nb[0], li, "self_attn.k_norm.weight"), true);
        lw.qkv = .{ .fitq = try up.uploadStack(
            &.{
                try layerName(&nb[0], li, "self_attn.q_proj.weight"),
                try layerName(&nb[1], li, "self_attn.k_proj.weight"),
                try layerName(&nb[2], li, "self_attn.v_proj.weight"),
            },
            &.{ cfg.qProjWidth(), kvw, kvw },
            h,
            code,
        ) };
        lw.o = .{ .fitq = try up.uploadStack(&.{try layerName(&nb[0], li, "self_attn.o_proj.weight")}, &.{h}, qw, code) };
        lw.gate_up = .{ .fitq = try up.uploadStack(
            &.{
                try layerName(&nb[0], li, "mlp.gate_proj.weight"),
                try layerName(&nb[1], li, "mlp.up_proj.weight"),
            },
            &.{ inter, inter },
            h,
            code,
        ) };
        lw.down = .{ .fitq = try up.uploadStack(&.{try layerName(&nb[0], li, "mlp.down_proj.weight")}, &.{h}, inter, code) };
    }

    // HiddenStatesCorrectionQSA: keep [gate_proj, up_proj, q_in] unsplit at full K = 4096 so
    // rotated t6/t4 matrices (rot_in = 4096 or 2048) and plain8 (rot_in = 1) execute identically
    // over concatenated `[h_norm[j], e_norm]` without invalid column splitting.
    out.hc = .{
        .hidden_norm = try up.uploadNormF32("hidden_correction.hidden_norm.weight", true),
        .embed_norm = try up.uploadNormF32("hidden_correction.embed_norm.weight", true),
        .q_norm = try up.uploadNormF32("hidden_correction.attention.q_norm.weight", true),
        .k_norm = try up.uploadNormF32("hidden_correction.attention.k_norm.weight", true),
        .w_h = null,
        .w_e = null,
        .guq = try up.uploadStack(
            &.{
                "hidden_correction.gate_proj.weight",
                "hidden_correction.up_proj.weight",
                "hidden_correction.attention.q_in.weight",
            },
            &.{ hc_i, hc_i, qw },
            2 * h,
            code,
        ),
        .kv = .{ .fitq = try up.uploadStack(
            &.{ "hidden_correction.attention.k_in.weight", "hidden_correction.attention.v_in.weight" },
            &.{ kvw, kvw },
            h,
            code,
        ) },
        .down = .{ .fitq = try up.uploadStack(&.{"hidden_correction.down_proj.weight"}, &.{h}, hc_i, code) },
        .o = .{ .fitq = try up.uploadStack(&.{"hidden_correction.attention.o_proj.weight"}, &.{h}, qw, code) },
    };

    return out;
}

/// Plan all 25 DFly2-QSA dense projection call sites (`1 eh_proj + 5 * 4 trunk + 4 hc`) into `fs.kit`.
pub fn planKit(gpa: std.mem.Allocator, d: *const cuda.Driver, dr: anytype) !void {
    const fs = dr.w.fitq orelse return;
    const cap_block: u32 = @intCast(dr.max_bs * dr.config.block_size);
    const cap_step: u32 = @intCast(dr.max_bs);

    var calls: [25]fd.Call = undefined;
    var ci: usize = 0;
    calls[ci] = try dr.w.eh_proj.fitq.call(dr.eh_out, cap_step);
    ci += 1;
    for (dr.w.layers) |lw| {
        calls[ci] = try lw.qkv.fitq.call(dr.qkv_out, cap_block);
        ci += 1;
        calls[ci] = try lw.o.fitq.call(dr.norm_in, cap_block);
        ci += 1;
        calls[ci] = try lw.gate_up.fitq.call(dr.gu_out, cap_block);
        ci += 1;
        calls[ci] = try lw.down.fitq.call(dr.norm_in, cap_block);
        ci += 1;
    }
    calls[ci] = try dr.w.hc.kv.fitq.call(dr.hc_kv_raw, cap_block);
    ci += 1;
    calls[ci] = try dr.w.hc.guq.?.call(dr.e_proj, cap_step);
    ci += 1;
    calls[ci] = try dr.w.hc.down.fitq.call(dr.hc_down, cap_step);
    ci += 1;
    calls[ci] = try dr.w.hc.o.fitq.call(dr.hc_o_out, cap_step);
    ci += 1;
    std.debug.assert(ci == calls.len);

    fs.kit = try fd.Kit.init(gpa, d, fs.kernels(), cap_block, &calls);
}

/// Conservative upper bound of device bytes reserved at startup for an opt-in FITQ DFly2-QSA drafter
/// (used by `cuda_solo_fit.zig` before the `.fitq` file is opened). Covers worst-case `plain8`
/// repacked tiles + worst-case `t6` `dense_kit_once` + `vsum` + `fd.Kit.work` + FP32 norms +
/// transient upload stage + shared DFly2-QSA scratch at `max_bs`.
pub fn deviceBytesUpperBound(max_bs: usize) u64 {
    const p8 = read_mod.estimateRuntimeBudget(read_mod.Geometry.qwen4_35b, .plain8, max_bs, 192, false);
    const t6 = read_mod.estimateRuntimeBudget(read_mod.Geometry.qwen4_35b, .t6, max_bs, 192, false);
    const fitq_peak = @max(p8.peakLoadFitqBytes(), t6.peakLoadFitqBytes()) + t6.dense_kit_once_bytes + t6.vsum_bytes;
    return fitq_peak + load_mod.deviceScratchBytes(max_bs);
}

test "dfly2_qsa_fitq: FitqLin stacks columns with 8-byte aligned bf16 offsets and conservative budget stays below BF16" {
    const t = std.testing;
    const m0: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x1000, .n = 2048, .k = 4096, .srow = 0x100, .rot_in = 4096, .unit = 1.0 }, .isign = 0x200 };
    const m1: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x2000, .n = 2048, .k = 4096, .srow = 0x180, .rot_in = 4096, .unit = 1.0 }, .isign = 0x240 };
    const m2: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x3000, .n = 4096, .k = 4096, .srow = 0x200, .rot_in = 4096, .unit = 1.0 }, .isign = 0x280 };
    var guq: FitqLin = .{};
    try guq.push(m0);
    try guq.push(m1);
    try guq.push(m2);
    try t.expectEqual(@as(usize, 8192), guq.n);
    try t.expectEqual(@as(usize, 4096), guq.k);
    const c = try guq.call(0x10000, 16);
    try t.expectEqual(@as(usize, 3), c.n);
    try t.expectEqual(@as(u32, 16), c.max_rows);
    try t.expectEqual(@as(u64, 0x10000), c.outs[0]);
    try t.expectEqual(@as(u64, 0x10000 + 2048 * 2), c.outs[1]);
    try t.expectEqual(@as(u64, 0x10000 + 4096 * 2), c.outs[2]);
    try t.expectEqual(@as(u32, 8192), c.ldo[0]);
    try t.expectEqual(@as(u32, 8192), c.ldo[1]);
    try t.expectEqual(@as(u32, 8192), c.ldo[2]);

    // Mismatched K is refused fail-closed.
    const bad: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x4000, .n = 512, .k = 2048, .srow = 0x280, .rot_in = 2048, .unit = 1.0 }, .isign = 0x2c0 };
    try t.expectError(error.DFly2QSABadTensorShape, guq.push(bad));

    // FITQ upper bound at MAX_BS=16 stays strictly below BF16 total device reservation.
    const fitq_cap = deviceBytesUpperBound(16);
    const bf16_cap = load_mod.deviceBytes(16);
    try t.expect(fitq_cap > 0 and fitq_cap < bf16_cap);
}
