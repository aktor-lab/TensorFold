//! Host-side FITQ 1.0 DFly2-QSA validator, exact/norm decoder, byte-budget accounting, and CPU reference reader.
//! Zero CUDA imports: runs on any host via `zig build test-drafter-fitq` and shares the exact validation contract
//! enforced before any GPU allocation in `dfly2_qsa_fitq.zig`.
const std = @import("std");
const core = @import("core");

const fitq = core.fitq;
const st = core.safetensors;

/// Largest input Hadamard block supported by `cuda.fitq` kernels (`fitq_plan.zig:max_rot_in`).
pub const max_rot_in: usize = 4096;
/// Largest matrix input width supported by `cuda.fitq` kernels (`fitq_plan.zig:max_k`).
pub const max_k: usize = 32768;
/// Device allocation alignment used by DFly2-QSA weight/scratch bump layouts and `cuda.fitq.dense`.
pub const layout_align: u64 = 256;

/// Supported FITQ 1.0 linear encodings for DFly2-QSA drafters (`plain8`, `t6`, `t4`).
/// All other encodings (`plain6`, `t2`, `t2p5`, `t3`, `t3p5`, `t5`, etc.) are refused fail-closed.
pub const LinearCode = enum {
    plain8,
    t6,
    t4,

    pub fn parse(text: []const u8) ?LinearCode {
        if (std.mem.eql(u8, text, "plain8")) return .plain8;
        if (std.mem.eql(u8, text, "t6")) return .t6;
        if (std.mem.eql(u8, text, "t4")) return .t4;
        return null;
    }

    /// u32 words per 16x16 tile (`plain8`: 256 B = 64 words; `t6`: 48 words; `t4`: 32 words).
    pub fn words(c: LinearCode) u32 {
        return switch (c) {
            .plain8 => 64,
            .t6 => 48,
            .t4 => 32,
        };
    }

    /// Split-trellis codes (`t6`, `t4`) compute per-row value sums (`vsum`) for fast u4v decode.
    pub fn hasVsum(c: LinearCode) bool {
        return c == .t6 or c == .t4;
    }

    pub fn name(c: LinearCode) []const u8 {
        return @tagName(c);
    }
};

/// Parameterized DFly2-QSA geometry supporting both full Qwen4-35B-A3B (`H=2048, L=5`) and tiny
/// `loader_compat_kit` fixtures (`H=16, L=1`).
pub const Geometry = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    hc_intermediate: usize,
    use_output_gate: bool = true,

    /// Production Qwen4-35B-A3B (`qwen4_moe`) 5-layer DFly2-QSA geometry (73 tensors: 43 linear + 30 exact).
    pub const qwen4_35b: Geometry = .{
        .hidden = 2048,
        .intermediate = 6144,
        .layers = 5,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 256,
        .hc_intermediate = 2048,
        .use_output_gate = true,
    };

    /// Deterministic tiny 1-layer `loader_compat_kit` geometry (29 tensors: 15 linear + 14 exact).
    pub const tiny_fixture: Geometry = .{
        .hidden = 16,
        .intermediate = 16,
        .layers = 1,
        .heads = 2,
        .kv_heads = 1,
        .head_dim = 16,
        .hc_intermediate = 16,
        .use_output_gate = true,
    };

    pub fn queryWidth(g: Geometry) usize {
        return g.heads * g.head_dim;
    }

    pub fn qProjWidth(g: Geometry) usize {
        return g.queryWidth() * (if (g.use_output_gate) @as(usize, 2) else 1);
    }

    pub fn kvWidth(g: Geometry) usize {
        return g.kv_heads * g.head_dim;
    }

    pub fn expectedExactCount(g: Geometry) usize {
        // 1 norm.weight + 3 mtp_fusion (enorm, hnorm, gate) + 4 hc norms + 2 conf_head + 4 * layers
        return 10 + 4 * g.layers;
    }

    pub fn expectedLinearCount(g: Geometry) usize {
        // 1 eh_proj + 7 hc linears + 7 * layers
        return 8 + 7 * g.layers;
    }

    pub fn expectedTensorCount(g: Geometry) usize {
        return g.expectedExactCount() + g.expectedLinearCount();
    }
};

pub const Refusal = error{
    DFly2QSAFitqTargetRequired,
    DFly2QSAFitqPartial,
    DFly2QSAFitqSnapshot,
    DFly2QSAFitqNames,
    DFly2QSAFitqSchema,
    DFly2QSAFitqCode,
    DFly2QSAFitqRole,
    DFly2QSAFitqSkippedRecord,
    DFly2QSAFitqTensorCount,
    DFly2QSAFitqMissingTensor,
    DFly2QSAFitqUnexpectedKind,
    DFly2QSAFitqNotBf16,
    DFly2QSAFitqBadShape,
    DFly2QSAFitqBadRotation,
    DFly2QSAFitqBadSigns,
    DFly2QSAFitqBadParts,
    DFly2QSAFitqNonFinite,
    DFly2QSAFitqOrphanSigns,
};

/// Verified summary of a FITQ 1.0 DFly2-QSA file, separating on-disk packed payload bytes from
/// runtime repacked device allocations.
pub const ValidationSummary = struct {
    linear_code: LinearCode,
    exact_count: usize,
    linear_count: usize,
    sign_count: usize,
    hc_max_rot_in: usize,
    /// True when any `hidden_correction.{gate_proj,up_proj,attention.q_in}` has `rot_in > hidden`,
    /// proving that column-splitting along `K = 2 * hidden` is mathematically invalid.
    hc_requires_concat: bool,
    /// Sum of stored payload part bytes across all linear, scale, sign, and exact records.
    packed_storage_bytes: u64,
    /// Sum of `cuda.fitq.layout(code, N, K)` repacked tile bytes across all linear records.
    repacked_tile_bytes: u64,
    /// Sum of `rows128(N) * 4` per-row value-sum bytes for `t6`/`t4` (0 for `plain8`).
    vsum_bytes: u64,
    /// Sum of 256-byte aligned device exact tensor bytes (FP32 Gemma norms + FP32 conf_w + BF16 gate).
    exact_device_bytes: u64,
    /// Largest single linear payload part (`u8` or `streams`) needed for transient repack staging.
    max_stage_bytes: u64,
};

/// Runtime VRAM budget breakdown separating packed storage from actual device allocations.
pub const RuntimeBudget = struct {
    /// On-disk packed payload bytes (quantized weights + FP16 s_row + signs + exact BF16).
    packed_storage_bytes: u64,
    /// Repacked kernel-order weight tile bytes on device (aligned 256B per matrix).
    repacked_tiles_bytes: u64,
    /// Device FP16 row scales + deduplicated input sign bitvectors (aligned 256B per buffer).
    scales_and_signs_bytes: u64,
    /// Device int32 per-row value sums (`rows128(N) * 4`) for `t6`/`t4` (0 for `plain8`).
    vsum_bytes: u64,
    /// Device exact tensors: FP32 Gemma (+1.0) norms + FP32 conf_w + BF16 fusion_gate (256B aligned).
    exact_device_bytes: u64,
    /// `cuda.fitq.dense.Kit.work` buffer bytes (producer int8 rows + acc + cnt + spread + nacc + segs).
    dense_kit_work_bytes: u64,
    /// `cuda.fitq.dense.Kit.once` decode-once table bytes (`0` for `plain8`; `12 MiB` for `t6`/`t4` at cap=128).
    dense_kit_once_bytes: u64,
    /// Standalone `cuda.fitq.Kernels` Split-K scratch (`0` when borrowing target `Kernels`; `12 MiB` standalone).
    own_kernels_sk_bytes: u64,
    /// Peak transient upload staging (`max_stage_bytes + rowPitch(max_k)`), freed immediately after load.
    peak_upload_stage_bytes: u64,

    pub fn steadyStateFitqBytes(b: RuntimeBudget) u64 {
        return b.repacked_tiles_bytes + b.scales_and_signs_bytes + b.vsum_bytes +
            b.exact_device_bytes + b.dense_kit_work_bytes + b.dense_kit_once_bytes + b.own_kernels_sk_bytes;
    }

    pub fn peakLoadFitqBytes(b: RuntimeBudget) u64 {
        return b.steadyStateFitqBytes() + b.peak_upload_stage_bytes;
    }
};

fn align256(n: u64) u64 {
    return std.mem.alignForward(u64, @max(n, 1), layout_align);
}

pub fn rows128(n: usize) usize {
    return (n + 127) / 128 * 128;
}

pub fn rowPitch(k: usize) usize {
    return (k + 63) / 64 * 64;
}

/// Kernel-order repacked tile bytes (mirrors `cuda/fitq_plan.zig:layout`).
pub fn repackedLayoutBytes(code: LinearCode, n: usize, k: usize) u64 {
    return @as(u64, rows128(n) / 128) * @as(u64, (k + 63) / 64) * @as(u64, code.words()) * 32 * 4;
}

/// File-order linear part bytes (`u8` for `plain8`, `streams` for `t6`/`t4`).
pub fn linearPartBytes(code: LinearCode, n: usize, k: usize) u64 {
    return @as(u64, n / 16) * @as(u64, k / 16) * @as(u64, code.words()) * 4;
}

/// Whether a `K = 2 * hidden` HiddenStatesCorrection matrix with input rotation block `rot_in`
/// can legally be column-split into `[N, hidden]` halves without mixing `[h_norm, e_norm]`.
/// When `rot_in > hidden` (e.g. `rot_in = 4096` on `H = 2048`), the Hadamard transform mixes both
/// halves across the boundary, so column splitting is mathematically invalid.
pub fn canColumnSplitHc(rot_in: usize, hidden: usize) bool {
    return rot_in >= 1 and std.math.isPowerOfTwo(rot_in) and rot_in <= hidden;
}

fn metaText(node: anytype, path: []const []const u8) ?[]const u8 {
    var n = node;
    for (path) |key| n = n.get(key) orelse return null;
    return n.string();
}

/// Returns true iff a FITQ 1.0 `meta` object identifies a DFly2-QSA drafter written by the FITQ drafter converter
/// (`meta.drafter.schema == "dfly2_qsa"` or `meta.drafter.source.config` naming `DFly2QSADraftModel` / `dfly2_qsa`).
pub fn isDfly2QsaFitqMeta(meta: anytype) bool {
    const d = meta.get("drafter") orelse return false;
    if (d.get("schema")) |sc| {
        if (sc.string()) |s| {
            if (std.mem.eql(u8, s, "dfly2_qsa")) return true;
        }
    }
    const src = d.get("source") orelse return false;
    const cfg = src.get("config") orelse return false;
    if (cfg.get("dfly2_qsa_config") != null) return true;
    if (cfg.get("model_type")) |mt| {
        if (mt.string()) |s| {
            if (std.mem.eql(u8, s, "dfly2_qsa")) return true;
        }
    }
    if (cfg.get("architectures")) |arch| {
        if (arch.v == .array and arch.v.array.len == 1) {
            if (arch.v.array[0].string()) |s| {
                if (std.mem.eql(u8, s, "DFly2QSADraftModel")) return true;
            }
        }
    }
    return false;
}

/// Extract the exact canonical JSON byte slice of `meta.drafter.source.config` from `header_text` when present
/// and non-empty (the FITQ drafter converter writes `drafter.fitq` without a sibling `config.json` on disk).
pub fn embeddedConfigSlice(meta: anytype, header_text: []const u8) ?[]const u8 {
    const d = meta.get("drafter") orelse return null;
    const src = d.get("source") orelse return null;
    const cfg = src.get("config") orelse return null;
    const members = cfg.object() orelse return null;
    if (members.len == 0) return null;
    if (cfg.end <= cfg.begin or cfg.end > header_text.len) return null;
    return header_text[cfg.begin..cfg.end];
}

/// Returns true iff `name` is one of the 11 DFly2-QSA Gemma RMSNorm families that require `+1.0` in FP32.
/// Returns false for `mtp_fusion.gate`, `confidence_head.proj.weight`, and `confidence_head.proj.bias`.
pub fn isGemmaNormName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "norm.weight")) return true;
    if (std.mem.eql(u8, name, "mtp_fusion.enorm.weight")) return true;
    if (std.mem.eql(u8, name, "mtp_fusion.hnorm.weight")) return true;
    if (std.mem.eql(u8, name, "hidden_correction.hidden_norm.weight")) return true;
    if (std.mem.eql(u8, name, "hidden_correction.embed_norm.weight")) return true;
    if (std.mem.eql(u8, name, "hidden_correction.attention.q_norm.weight")) return true;
    if (std.mem.eql(u8, name, "hidden_correction.attention.k_norm.weight")) return true;
    if (std.mem.startsWith(u8, name, "layers.")) {
        return std.mem.endsWith(u8, name, ".input_layernorm.weight") or
            std.mem.endsWith(u8, name, ".post_attention_layernorm.weight") or
            std.mem.endsWith(u8, name, ".self_attn.q_norm.weight") or
            std.mem.endsWith(u8, name, ".self_attn.k_norm.weight");
    }
    return false;
}

/// Decode an `exact` BF16 record into FP32 (applying Gemma `+1.0` when `add_one` is true), refusing non-finite values.
pub fn decodeExactBf16ToF32(gpa: std.mem.Allocator, r: *const fitq.Record, add_one: bool) ![]f32 {
    if (r.kind != .exact) return error.DFly2QSAFitqUnexpectedKind;
    if (r.dtype != .bf16) return error.DFly2QSAFitqNotBf16;
    const raw = r.parts.data;
    if (raw.len != 2 * r.numel()) return error.DFly2QSAFitqBadParts;
    const count = r.numel();
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    for (0..count) |i| {
        const bits = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(val)) return error.DFly2QSAFitqNonFinite;
        out[i] = if (add_one) val + 1.0 else val;
    }
    return out;
}

/// CPU reference dequantization of a `plain8` or `packed` (`t6`/`t4`) record to original-basis FP32 (SPEC §7.4).
pub fn decodeLinearToF32(gpa: std.mem.Allocator, f: *const fitq.File, r: *const fitq.Record) ![]f32 {
    if (r.kind != .plain8 and r.kind != .@"packed") return error.DFly2QSAFitqUnexpectedKind;
    if (r.rank != 2) return error.DFly2QSAFitqBadShape;
    const rows = r.shape[0];
    const k = r.shape[1];
    const step = @min(fitq.decode.rowStep(r), rows);
    const q = try gpa.alloc(u8, step * k);
    defer gpa.free(q);
    const w = try gpa.alloc(f32, step * k);
    defer gpa.free(w);
    const x = try gpa.alloc(f64, step * k);
    defer gpa.free(x);
    const orig = try gpa.alloc(f32, rows * k);
    errdefer gpa.free(orig);

    const sign_in: []const u8 = if (r.sign_in) |sn|
        (f.record(sn) orelse return error.DFly2QSAFitqBadSigns).parts.bits
    else
        &.{};

    var lo: usize = 0;
    while (lo < rows) : (lo += step) {
        const hi = @min(rows, lo + step);
        fitq.decode.rows(r, lo, hi, q, w);
        fitq.decode.original(r, sign_in, lo, hi, w, orig[lo * k ..], x);
    }
    return orig;
}

fn checkFiniteBf16Bytes(bytes: []const u8) !void {
    if (bytes.len % 2 != 0) return error.DFly2QSAFitqBadParts;
    const count = bytes.len / 2;
    for (0..count) |i| {
        const bits = std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(val)) return error.DFly2QSAFitqNonFinite;
    }
}

fn checkRowScalesF16(s_row: []const u8, n: usize) !void {
    if (s_row.len != 2 * n) return error.DFly2QSAFitqBadParts;
    for (0..n) |i| {
        const bits = std.mem.readInt(u16, s_row[2 * i ..][0..2], .little);
        const val = fitq.codes.f16ToF32(bits);
        if (!std.math.isFinite(val) or val == 0.0) return error.DFly2QSAFitqNonFinite;
    }
}

fn checkSignPadBitsZero(bits: []const u8, n: usize) !void {
    const need_bytes = ((n + 31) / 32) * 4;
    if (bits.len != need_bytes) return error.DFly2QSAFitqBadSigns;
    const total_bits = need_bytes * 8;
    var i = n;
    while (i < total_bits) : (i += 1) {
        if (fitq.codes.signBit(bits, i) != 0) return error.DFly2QSAFitqBadSigns;
    }
}

fn refuse(why: ?*fitq.Why, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (why) |w| {
        w.len = if (std.fmt.bufPrint(&w.buf, "dfly2-qsa fitq: " ++ fmt, args)) |t| t.len else |_| w.buf.len;
    } else {
        std.log.err("dfly2-qsa fitq: " ++ fmt, args);
    }
    return err;
}

fn validateExactRecord(
    f: *const fitq.File,
    name: []const u8,
    shape: []const usize,
    summary: *ValidationSummary,
    why: ?*fitq.Why,
) !void {
    const r = try f.index.lookup(name, why) orelse
        return refuse(why, error.DFly2QSAFitqMissingTensor, "missing required exact tensor '{s}'", .{name});
    if (r.kind != .exact)
        return refuse(why, error.DFly2QSAFitqUnexpectedKind, "'{s}' has kind {t}, expected exact", .{ name, r.kind });
    if (!std.mem.eql(u8, r.role, "drafter"))
        return refuse(why, error.DFly2QSAFitqRole, "'{s}' has role '{s}', expected 'drafter'", .{ name, r.role });
    if (r.dtype != .bf16)
        return refuse(why, error.DFly2QSAFitqNotBf16, "'{s}' has dtype {s}, expected bf16", .{ name, if (r.dtype) |dt| @tagName(dt) else "(none)" });
    if (r.rank != shape.len or !std.mem.eql(usize, r.shape[0..r.rank], shape))
        return refuse(why, error.DFly2QSAFitqBadShape, "'{s}' has shape {any}, expected {any}", .{ name, r.shape[0..r.rank], shape });
    const want_bytes = 2 * r.numel();
    if (r.parts.data.len != want_bytes)
        return refuse(why, error.DFly2QSAFitqBadParts, "'{s}' data part has {d} bytes, expected {d}", .{ name, r.parts.data.len, want_bytes });
    try checkFiniteBf16Bytes(r.parts.data);
    summary.exact_count += 1;
    summary.packed_storage_bytes += want_bytes;
    // Device storage: FP32 for Gemma norms and conf_w, BF16 for mtp_fusion.gate, host scalar for conf_b.
    if (std.mem.eql(u8, name, "mtp_fusion.gate")) {
        summary.exact_device_bytes += align256(want_bytes);
    } else if (!std.mem.eql(u8, name, "confidence_head.proj.bias")) {
        summary.exact_device_bytes += align256(@as(u64, r.numel()) * 4);
    }
}

fn validateLinearRecord(
    f: *const fitq.File,
    name: []const u8,
    n: usize,
    k: usize,
    expected_code: LinearCode,
    seen_signs: *std.StringHashMapUnmanaged(void),
    gpa: std.mem.Allocator,
    summary: *ValidationSummary,
    why: ?*fitq.Why,
) !usize {
    const r = try f.index.lookup(name, why) orelse
        return refuse(why, error.DFly2QSAFitqMissingTensor, "missing required linear tensor '{s}'", .{name});
    if (!std.mem.eql(u8, r.role, "drafter"))
        return refuse(why, error.DFly2QSAFitqRole, "'{s}' has role '{s}', expected 'drafter'", .{ name, r.role });
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return refuse(why, error.DFly2QSAFitqBadShape, "'{s}' has shape {any}, expected [{d}, {d}]", .{ name, r.shape[0..r.rank], n, k });
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0 or k > max_k)
        return refuse(why, error.DFly2QSAFitqBadShape, "'{s}' shape [{d}, {d}] outside kernel multiples of 16 / max_k={d}", .{ name, n, k, max_k });
    switch (expected_code) {
        .plain8 => {
            if (r.kind != .plain8 or r.code != null)
                return refuse(why, error.DFly2QSAFitqCode, "'{s}' is {t}, expected plain8", .{ name, r.kind });
        },
        .t6, .t4 => {
            if (r.kind != .@"packed")
                return refuse(why, error.DFly2QSAFitqCode, "'{s}' is {t}, expected packed {s}", .{ name, r.kind, expected_code.name() });
            const rc = r.code orelse return refuse(why, error.DFly2QSAFitqCode, "'{s}' missing packed code", .{name});
            if (!std.mem.eql(u8, rc.name(), expected_code.name()))
                return refuse(why, error.DFly2QSAFitqCode, "'{s}' code is '{s}', expected '{s}'", .{ name, rc.name(), expected_code.name() });
            if (!(r.unit > 0.0) or !std.math.isFinite(r.unit))
                return refuse(why, error.DFly2QSAFitqNonFinite, "'{s}' has non-finite/non-positive unit {d}", .{ name, r.unit });
        },
    }
    // DFly2-QSA drafters strictly disallow output rotation (`rot_out == 1`, empty `out_signs`).
    if (r.rot_out != 1 or r.parts.out_signs.len != 0)
        return refuse(why, error.DFly2QSAFitqBadRotation, "'{s}' has unsupported rot_out={d} (expected 1)", .{ name, r.rot_out });
    if (r.rot_in == 0 or !std.math.isPowerOfTwo(r.rot_in) or r.rot_in > max_rot_in or k % r.rot_in != 0)
        return refuse(why, error.DFly2QSAFitqBadRotation, "'{s}' has unsupported rot_in={d} for K={d}", .{ name, r.rot_in, k });

    const part = if (expected_code == .plain8) r.parts.u8 else r.parts.streams;
    const want_part = linearPartBytes(expected_code, n, k);
    if (part.len != want_part)
        return refuse(why, error.DFly2QSAFitqBadParts, "'{s}' payload part has {d} bytes, expected {d}", .{ name, part.len, want_part });
    try checkRowScalesF16(r.parts.s_row, n);

    if (r.rot_in == 1) {
        if (r.sign_in != null)
            return refuse(why, error.DFly2QSAFitqBadSigns, "'{s}' has sign_in with rot_in=1", .{name});
    } else {
        const sn = r.sign_in orelse
            return refuse(why, error.DFly2QSAFitqBadSigns, "'{s}' has rot_in={d} without sign_in", .{ name, r.rot_in });
        const sr = try f.index.lookup(sn, why) orelse
            return refuse(why, error.DFly2QSAFitqBadSigns, "'{s}' sign_in '{s}' missing", .{ name, sn });
        if (sr.kind != .signs or !std.mem.eql(u8, sr.role, "signs") or sr.n != k or sr.block != r.rot_in)
            return refuse(why, error.DFly2QSAFitqBadSigns, "'{s}' sign_in '{s}' mismatch (kind={t}, role='{s}', n={d}, block={d})", .{
                name, sn, sr.kind, sr.role, sr.n, sr.block,
            });
        try checkSignPadBitsZero(sr.parts.bits, k);
        if (!seen_signs.contains(sn)) {
            try seen_signs.put(gpa, sn, {});
            summary.sign_count += 1;
            summary.packed_storage_bytes += sr.parts.bits.len;
        }
    }

    summary.linear_count += 1;
    summary.packed_storage_bytes += want_part + r.parts.s_row.len;
    summary.repacked_tile_bytes += repackedLayoutBytes(expected_code, n, k);
    if (expected_code.hasVsum()) {
        summary.vsum_bytes += @as(u64, rows128(n)) * 4;
    }
    summary.max_stage_bytes = @max(summary.max_stage_bytes, want_part);
    return r.rot_in;
}

fn layerName(buf: *[96]u8, li: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix });
}

/// Strictly validate a FITQ 1.0 DFly2-QSA file against `geom` and `target` BEFORE any GPU upload.
/// Fails closed without fallback on missing/mismatched pairing, partial files, wrong snapshot/names/schema/code,
/// skipped/stray/missing records, wrong shapes/dtypes, non-finite weights/scales, or invalid rotation/signs.
/// Production entry point: logs refusal diagnostics via `std.log.err`.
pub fn validateFile(gpa: std.mem.Allocator, f: *const fitq.File, geom: Geometry, target: ?fitq.Target) !ValidationSummary {
    return validateFileWithWhy(gpa, f, geom, target, null);
}

/// Same strict validation as `validateFile`, routing refusal diagnostics into per-call `why` when non-null
/// (preserving `std.log.err` diagnostics on the production path when `why == null`).
pub fn validateFileWithWhy(
    gpa: std.mem.Allocator,
    f: *const fitq.File,
    geom: Geometry,
    target: ?fitq.Target,
    why: ?*fitq.Why,
) !ValidationSummary {
    const want_target = target orelse
        return refuse(why, error.DFly2QSAFitqTargetRequired, "target is not a FITQ file; refusing unpaired FITQ drafter", .{});
    if (f.partial != null)
        return refuse(why, error.DFly2QSAFitqPartial, "meta.partial is set; partial layer-set files are not valid drafters", .{});
    if (f.snapshot == null or !std.mem.eql(u8, f.snapshot.?, "1.0"))
        return refuse(why, error.DFly2QSAFitqSnapshot, "meta.snapshot is '{s}', expected '1.0'", .{f.snapshot orelse "(none)"});
    if (f.index.skipped.len > 0)
        return refuse(why, error.DFly2QSAFitqSkippedRecord, "refusing file with {d} unknown/skipped records", .{f.index.skipped.len});
    if (why) |w| {
        try fitq.pairDrafter(f, want_target, w);
    } else {
        var pair_why: fitq.Why = .{};
        fitq.pairDrafter(f, want_target, &pair_why) catch |err| {
            std.log.err("dfly2-qsa fitq: target pairing refused: {s}", .{pair_why.text()});
            return err;
        };
    }

    const meta = f.root.get("meta") orelse return refuse(why, error.DFly2QSAFitqSchema, "meta object missing", .{});
    const layers_prefix = metaText(meta, &.{ "names", "layers" }) orelse "(none)";
    if (!std.mem.eql(u8, layers_prefix, "layers."))
        return refuse(why, error.DFly2QSAFitqNames, "meta.names.layers is '{s}', expected 'layers.'", .{layers_prefix});
    const schema = metaText(meta, &.{ "drafter", "schema" }) orelse "(none)";
    if (!std.mem.eql(u8, schema, "dfly2_qsa"))
        return refuse(why, error.DFly2QSAFitqSchema, "meta.drafter.schema is '{s}', expected 'dfly2_qsa'", .{schema});
    const linear_txt = metaText(meta, &.{ "drafter", "linear" }) orelse "(none)";
    const linear_code = LinearCode.parse(linear_txt) orelse
        return refuse(why, error.DFly2QSAFitqCode, "meta.drafter.linear is '{s}', expected one of plain8, t6, t4", .{linear_txt});

    // Global role & record-count checks: zero rogue records, zero unexpected roles.
    var non_sign_count: usize = 0;
    var total_sign_records: usize = 0;
    for (f.records()) |r| {
        if (r.kind == .signs) {
            if (!std.mem.eql(u8, r.role, "signs"))
                return refuse(why, error.DFly2QSAFitqRole, "signs record '{s}' has role '{s}', expected 'signs'", .{ r.name, r.role });
            total_sign_records += 1;
        } else {
            if (!std.mem.eql(u8, r.role, "drafter"))
                return refuse(why, error.DFly2QSAFitqRole, "record '{s}' has role '{s}', expected 'drafter'", .{ r.name, r.role });
            non_sign_count += 1;
        }
    }
    const want_total = geom.expectedTensorCount();
    if (non_sign_count != want_total)
        return refuse(why, error.DFly2QSAFitqTensorCount, "expected {d} non-sign drafter records, found {d}", .{ want_total, non_sign_count });

    var summary: ValidationSummary = .{
        .linear_code = linear_code,
        .exact_count = 0,
        .linear_count = 0,
        .sign_count = 0,
        .hc_max_rot_in = 1,
        .hc_requires_concat = false,
        .packed_storage_bytes = 0,
        .repacked_tile_bytes = 0,
        .vsum_bytes = 0,
        .exact_device_bytes = 0,
        .max_stage_bytes = 0,
    };
    var seen_signs: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_signs.deinit(gpa);

    const h = geom.hidden;
    const inter = geom.intermediate;
    const hc_i = geom.hc_intermediate;
    const d = geom.head_dim;
    const qw = geom.queryWidth();
    const qpw = geom.qProjWidth();
    const kvw = geom.kvWidth();

    // Exact BF16 tensors (norms + gate + confidence_head):
    try validateExactRecord(f, "norm.weight", &.{h}, &summary, why);
    try validateExactRecord(f, "mtp_fusion.enorm.weight", &.{h}, &summary, why);
    try validateExactRecord(f, "mtp_fusion.hnorm.weight", &.{h}, &summary, why);
    try validateExactRecord(f, "mtp_fusion.gate", &.{h}, &summary, why);
    try validateExactRecord(f, "hidden_correction.hidden_norm.weight", &.{h}, &summary, why);
    try validateExactRecord(f, "hidden_correction.embed_norm.weight", &.{h}, &summary, why);
    try validateExactRecord(f, "hidden_correction.attention.q_norm.weight", &.{d}, &summary, why);
    try validateExactRecord(f, "hidden_correction.attention.k_norm.weight", &.{d}, &summary, why);
    try validateExactRecord(f, "confidence_head.proj.weight", &.{ 1, h }, &summary, why);
    try validateExactRecord(f, "confidence_head.proj.bias", &.{1}, &summary, why);

    // Non-layer linear tensors:
    _ = try validateLinearRecord(f, "mtp_fusion.eh_proj.weight", h, 2 * h, linear_code, &seen_signs, gpa, &summary, why);
    const hc_gate_rot = try validateLinearRecord(f, "hidden_correction.gate_proj.weight", hc_i, 2 * h, linear_code, &seen_signs, gpa, &summary, why);
    const hc_up_rot = try validateLinearRecord(f, "hidden_correction.up_proj.weight", hc_i, 2 * h, linear_code, &seen_signs, gpa, &summary, why);
    const hc_qin_rot = try validateLinearRecord(f, "hidden_correction.attention.q_in.weight", qw, 2 * h, linear_code, &seen_signs, gpa, &summary, why);
    summary.hc_max_rot_in = @max(hc_gate_rot, @max(hc_up_rot, hc_qin_rot));
    summary.hc_requires_concat = !canColumnSplitHc(summary.hc_max_rot_in, h);

    _ = try validateLinearRecord(f, "hidden_correction.down_proj.weight", h, hc_i, linear_code, &seen_signs, gpa, &summary, why);
    _ = try validateLinearRecord(f, "hidden_correction.attention.k_in.weight", kvw, h, linear_code, &seen_signs, gpa, &summary, why);
    _ = try validateLinearRecord(f, "hidden_correction.attention.v_in.weight", kvw, h, linear_code, &seen_signs, gpa, &summary, why);
    _ = try validateLinearRecord(f, "hidden_correction.attention.o_proj.weight", h, qw, linear_code, &seen_signs, gpa, &summary, why);

    // Trunk layers 0..geom.layers:
    var nb: [96]u8 = undefined;
    for (0..geom.layers) |li| {
        try validateExactRecord(f, try layerName(&nb, li, "input_layernorm.weight"), &.{h}, &summary, why);
        try validateExactRecord(f, try layerName(&nb, li, "post_attention_layernorm.weight"), &.{h}, &summary, why);
        try validateExactRecord(f, try layerName(&nb, li, "self_attn.q_norm.weight"), &.{d}, &summary, why);
        try validateExactRecord(f, try layerName(&nb, li, "self_attn.k_norm.weight"), &.{d}, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "self_attn.q_proj.weight"), qpw, h, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "self_attn.k_proj.weight"), kvw, h, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "self_attn.v_proj.weight"), kvw, h, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "self_attn.o_proj.weight"), h, qw, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "mlp.gate_proj.weight"), inter, h, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "mlp.up_proj.weight"), inter, h, linear_code, &seen_signs, gpa, &summary, why);
        _ = try validateLinearRecord(f, try layerName(&nb, li, "mlp.down_proj.weight"), h, inter, linear_code, &seen_signs, gpa, &summary, why);
    }

    if (summary.exact_count != geom.expectedExactCount() or summary.linear_count != geom.expectedLinearCount()) {
        return refuse(why, error.DFly2QSAFitqTensorCount, "validated counts ({d} exact, {d} linear) mismatch geometry", .{ summary.exact_count, summary.linear_count });
    }
    if (total_sign_records != summary.sign_count)
        return refuse(why, error.DFly2QSAFitqOrphanSigns, "found {d} sign records, but only {d} are referenced by linears", .{ total_sign_records, summary.sign_count });
    return summary;
}

/// Compute exact analytical runtime VRAM budget for a DFly2-QSA FITQ configuration, explicitly
/// distinguishing packed on-disk storage from repacked device allocations and `cuda.fitq.dense.Kit` scratch.
pub fn estimateRuntimeBudget(geom: Geometry, code: LinearCode, max_bs: usize, sms: u32, own_kernels: bool) RuntimeBudget {
    const h = geom.hidden;
    const inter = geom.intermediate;
    const hc_i = geom.hc_intermediate;
    const d = geom.head_dim;
    const qw = geom.queryWidth();
    const qpw = geom.qProjWidth();
    const kvw = geom.kvWidth();
    const has_signs = code != .plain8;

    const Shape = struct { n: usize, k: usize, count: usize };
    const linears = [_]Shape{
        .{ .n = h, .k = 2 * h, .count = 1 }, // eh_proj
        .{ .n = qpw, .k = h, .count = geom.layers }, // q_proj
        .{ .n = kvw, .k = h, .count = 2 * geom.layers }, // k_proj, v_proj
        .{ .n = h, .k = qw, .count = geom.layers }, // o_proj
        .{ .n = inter, .k = h, .count = 2 * geom.layers }, // gate_proj, up_proj
        .{ .n = h, .k = inter, .count = geom.layers }, // down_proj
        .{ .n = hc_i, .k = 2 * h, .count = 2 }, // hc gate_proj, up_proj
        .{ .n = h, .k = hc_i, .count = 1 }, // hc down_proj
        .{ .n = qw, .k = 2 * h, .count = 1 }, // hc q_in
        .{ .n = kvw, .k = h, .count = 2 }, // hc k_in, v_in
        .{ .n = h, .k = qw, .count = 1 }, // hc o_proj
    };

    var packed_b: u64 = 0;
    var repacked_b: u64 = 0;
    var scales_signs_b: u64 = 0;
    var vsum_b: u64 = 0;
    var max_stage: u64 = 0;
    var k_most: usize = 0;

    for (linears) |s| {
        const part_b = linearPartBytes(code, s.n, s.k);
        const srow_b: u64 = @as(u64, s.n) * 2;
        const sign_b: u64 = if (has_signs) @as(u64, ((s.k + 31) / 32) * 4) else 0;
        const lay_b = repackedLayoutBytes(code, s.n, s.k);
        const vs_b: u64 = if (code.hasVsum()) @as(u64, rows128(s.n)) * 4 else 0;

        packed_b += @as(u64, s.count) * (part_b + srow_b + sign_b);
        repacked_b += @as(u64, s.count) * align256(lay_b);
        scales_signs_b += @as(u64, s.count) * (align256(srow_b) + (if (has_signs) align256(sign_b) else 0));
        vsum_b += @as(u64, s.count) * (if (vs_b > 0) align256(vs_b) else 0);
        max_stage = @max(max_stage, part_b);
        k_most = @max(k_most, s.k);
    }

    // Exact BF16 storage on disk:
    //   5 global H-norms (norm, enorm, hnorm, hc.hidden_norm, hc.embed_norm) + 2*layers H-norms
    // + 2 hc D-norms + 2*layers D-norms + fusion_gate (H) + conf_w (H) + conf_b (1)
    const n_h_norms: u64 = 5 + 2 * @as(u64, geom.layers);
    const n_d_norms: u64 = 2 + 2 * @as(u64, geom.layers);
    const exact_disk_b: u64 = (n_h_norms * h + n_d_norms * d + h + h + 1) * 2;
    packed_b += exact_disk_b;

    // Exact device bytes (FP32 for norms + conf_w, BF16 for fusion_gate, host scalar for conf_b):
    const exact_dev_b: u64 =
        n_h_norms * align256(@as(u64, h) * 4) +
        n_d_norms * align256(@as(u64, d) * 4) +
        align256(@as(u64, h) * 2) + // mtp_fusion.gate
        align256(@as(u64, h) * 4); // confidence_head.proj.weight

    // `cuda.fitq.dense.Kit` work buffer estimate (mirrors `fitq_dense.zig:Kit.init`):
    const cap_rows: usize = max_bs * 8;
    const rows_bytes = align256(@as(u64, cap_rows) * @as(u64, rowPitch(k_most)) + 2 * @as(u64, cap_rows) * 4);
    // Largest acc/cnt call is trunk `gate_up` (`2 * inter`) or `qkv` (`qpw + 2*kvw`):
    const acc_gu = 2 * align256(128 * @as(u64, rows128(inter)) * 4);
    const acc_qkv = align256(128 * @as(u64, rows128(qpw)) * 4) + 2 * align256(128 * @as(u64, rows128(kvw)) * 4);
    const acc_most = @max(acc_gu, acc_qkv);
    const cnt_gu = 2 * align256(4 * @as(u64, rows128(inter) / 128) * 4);
    const cnt_qkv = align256(4 * @as(u64, rows128(qpw) / 128) * 4) + 2 * align256(4 * @as(u64, rows128(kvw) / 128) * 4);
    const cnt_most = @max(cnt_gu, cnt_qkv);
    const rot_spread_b = align256(16 * 64 * 4); // fitq_plan.rot_spread_bytes = 4096
    // Conservative narrow-driver split-K accumulator bound (largest single-segment launch: down_proj or o_proj):
    const kt_most: u64 = @as(u64, (k_most + 63) / 64);
    const nb_h: u64 = @max(1, @as(u64, rows128(h) / 128));
    const nks_most: u64 = @max(1, @min((2 * @as(u64, @max(sms, 1))) / nb_h, kt_most / 4));
    const nacc_most = align256(nks_most * 16 * @as(u64, rows128(h)) * 4);
    // Segment table bytes across 25 calls (43 total Seg structs of 144 B each, 256B aligned per call):
    const seg_bytes: u64 = (1 + 4 * @as(u64, geom.layers) + 4) * align256(3 * 144);
    const dense_work_b = rows_bytes + acc_most + cnt_most + rot_spread_b + nacc_most + seg_bytes;

    // `cuda.fitq.dense.Kit.once`: allocated only when `cap_rows > 64` AND `code != .plain8`
    // for narrow-N large-K calls (`blocks <= 64`, `k_most >= 4096`, i.e., `down_proj` [2048, 6144]).
    const dense_once_b: u64 = if (cap_rows > 64 and code != .plain8 and k_most >= 4096 and nb_h <= 64)
        nb_h * 2 * @as(u64, (k_most + 255) / 256) * 128 * 128
    else
        0;

    // Standalone `cuda.fitq.Kernels` allocates `pre_sk_total_bytes = 192 * 16384 * 4 + 64 * 4 = 12,583,168 B`.
    // When borrowing the target FITQ engine's `Kernels`, this is 0 B!
    const own_sk_b: u64 = if (own_kernels) (192 * 16384 * 4 + 64 * 4) else 0;

    const ones_stage_b: u64 = if (code.hasVsum()) align256(@as(u64, rowPitch(k_most))) else 0;
    return .{
        .packed_storage_bytes = packed_b,
        .repacked_tiles_bytes = repacked_b,
        .scales_and_signs_bytes = scales_signs_b,
        .vsum_bytes = vsum_b,
        .exact_device_bytes = exact_dev_b,
        .dense_kit_work_bytes = dense_work_b,
        .dense_kit_once_bytes = dense_once_b,
        .own_kernels_sk_bytes = own_sk_b,
        .peak_upload_stage_bytes = align256(max_stage) + ones_stage_b,
    };
}

// ============================================================================
// Host-side CPU tests (zero GPU required; run via `zig build test-drafter-fitq`)
// ============================================================================

fn compatKitRoot() ![]const u8 {
    const raw = std.c.getenv("TF_DFLY2_COMPAT_KIT_DIR") orelse return error.SkipZigTest;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (txt.len == 0) return error.SkipZigTest;
    return txt;
}

fn openKitTarget(gpa: std.mem.Allocator, io: std.Io, kit_root: []const u8, rel: []const u8) !fitq.Target {
    var pb: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/{s}", .{ kit_root, rel });
    var tf = try fitq.File.open(gpa, io, path, .{ .every = true });
    defer tf.close(io);
    return tf.target;
}

fn verifyFixtureAgainstRef(
    gpa: std.mem.Allocator,
    io: std.Io,
    kit_root: []const u8,
    fixture_dir: []const u8,
    want_code: LinearCode,
    want_hc_concat: bool,
    want_signs: usize,
    t1: fitq.Target,
    t2: fitq.Target,
) !void {
    const t = std.testing;
    var pb: [512]u8 = undefined;
    const fitq_path = try std.fmt.bufPrint(&pb, "{s}/{s}/drafter.fitq", .{ kit_root, fixture_dir });
    var f = try fitq.File.open(gpa, io, fitq_path, .{ .every = true });
    defer f.close(io);

    // Generic tier-independent pairing: succeeds against BOTH tier1 and tier2 targets.
    const s1 = try validateFile(gpa, &f, Geometry.tiny_fixture, t1);
    const s2 = try validateFile(gpa, &f, Geometry.tiny_fixture, t2);
    try t.expectEqual(want_code, s1.linear_code);
    try t.expectEqual(s1.packed_storage_bytes, s2.packed_storage_bytes);
    try t.expectEqual(@as(usize, 14), s1.exact_count);
    try t.expectEqual(@as(usize, 15), s1.linear_count);
    try t.expectEqual(want_signs, s1.sign_count);
    try t.expectEqual(want_hc_concat, s1.hc_requires_concat);
    try t.expect(s1.repacked_tile_bytes > 0);
    try t.expectEqual(want_code.hasVsum(), s1.vsum_bytes > 0);

    // Unpaired load (target == null) must fail closed; route anticipated refusal to per-call sink.
    var why: fitq.Why = .{};
    try t.expectError(error.DFly2QSAFitqTargetRequired, validateFileWithWhy(gpa, &f, Geometry.tiny_fixture, null, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "unpaired FITQ drafter") != null);
    // Wrong geometry (full 73-tensor Qwen4 vs 29-tensor tiny fixture) must fail closed.
    why = .{};
    try t.expectError(error.DFly2QSAFitqTensorCount, validateFileWithWhy(gpa, &f, Geometry.qwen4_35b, t1, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "expected 73 non-sign drafter records, found 29") != null);

    // Verify every single tensor against `dequantized_ref_fp32.safetensors`.
    var rb: [512]u8 = undefined;
    const ref_path = try std.fmt.bufPrint(&rb, "{s}/{s}/dequantized_ref_fp32.safetensors", .{ kit_root, fixture_dir });
    var ref_file = try std.Io.Dir.cwd().openFile(io, ref_path, .{});
    defer ref_file.close(io);
    const ref_size = try ref_file.length(io);
    var lenb: [8]u8 = undefined;
    try t.expectEqual(@as(usize, 8), try ref_file.readPositionalAll(io, &lenb, 0));
    const hlen = try st.headerSize(std.mem.readInt(u64, &lenb, .little), ref_size);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const hdr_text = try arena.allocator().alloc(u8, hlen);
    try t.expectEqual(hlen, try ref_file.readPositionalAll(io, hdr_text, 8));
    const ents = try st.parseHeader(arena.allocator(), hdr_text, @intCast(ref_size - 8 - hlen));
    try t.expectEqual(@as(usize, 29), ents.count());

    for (f.records()) |*r| {
        if (r.kind == .signs) continue;
        const ent = ents.get(r.name) orelse return error.DFly2QSAFitqMissingTensor;
        try t.expectEqual(st.DType.f32, ent.dtype);
        const ref_bytes = try gpa.alloc(u8, ent.end - ent.begin);
        defer gpa.free(ref_bytes);
        try t.expectEqual(ref_bytes.len, try ref_file.readPositionalAll(io, ref_bytes, 8 + hlen + ent.begin));
        const n_elem = r.numel();
        try t.expectEqual(n_elem * 4, ref_bytes.len);

        if (r.kind == .exact) {
            const plain_f32 = try decodeExactBf16ToF32(gpa, r, false);
            defer gpa.free(plain_f32);
            for (plain_f32, 0..) |got, i| {
                const want: f32 = @bitCast(std.mem.readInt(u32, ref_bytes[4 * i ..][0..4], .little));
                try t.expectEqual(want, got);
            }
            // Verify Gemma +1.0 applies ONLY to the 11 norm families and NOT to gate/confidence_head.
            const add_one = isGemmaNormName(r.name);
            const loaded_f32 = try decodeExactBf16ToF32(gpa, r, add_one);
            defer gpa.free(loaded_f32);
            for (loaded_f32, plain_f32) |got, base| {
                const expect_val = if (add_one) base + 1.0 else base;
                try t.expectEqual(expect_val, got);
            }
        } else {
            const deq = try decodeLinearToF32(gpa, &f, r);
            defer gpa.free(deq);
            const k = r.shape[1];
            var lo: usize = 0;
            while (lo < deq.len) : (lo += k) {
                var max_diff: f64 = 0.0;
                var max_ref: f64 = 0.0;
                for (deq[lo..][0..k], lo..) |got, i| {
                    const want: f32 = @bitCast(std.mem.readInt(u32, ref_bytes[4 * i ..][0..4], .little));
                    max_diff = @max(max_diff, @abs(@as(f64, got) - @as(f64, want)));
                    max_ref = @max(max_ref, @abs(@as(f64, want)));
                }
                // SPEC §7.4 tolerance: <= 2^-22 * max|ref| (matches `dflash2_fitq_read.zig`).
                try t.expect(max_diff <= 0x1p-22 * @max(max_ref, 1.0));
            }
        }
    }
}

test "dfly2_qsa_fitq_read: loader_compat_kit plain8/t6/t4/t6_rot16 validate, pair across tiers, and match FP32 refs" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;
    const kit_root = try compatKitRoot();

    const t1 = openKitTarget(gpa, io, kit_root, "target/qwen4_target_tier1.fitq") catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    const t2 = try openKitTarget(gpa, io, kit_root, "target/qwen4_target_tier2.fitq");

    try verifyFixtureAgainstRef(gpa, io, kit_root, "fixtures/plain8", .plain8, false, 0, t1, t2);
    try verifyFixtureAgainstRef(gpa, io, kit_root, "fixtures/t6", .t6, true, 15, t1, t2);
    try verifyFixtureAgainstRef(gpa, io, kit_root, "fixtures/t4", .t4, true, 15, t1, t2);
    try verifyFixtureAgainstRef(gpa, io, kit_root, "fixtures/t6_rot16", .t6, false, 15, t1, t2);
}

test "dfly2_qsa_fitq_read: loader_compat_kit malformed fixtures and wrong targets fail closed" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;
    const kit_root = try compatKitRoot();

    const t1 = openKitTarget(gpa, io, kit_root, "target/qwen4_target_tier1.fitq") catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };

    var pb: [512]u8 = undefined;
    var why: fitq.Why = .{};
    // 1. Payload 1-byte corruption: refused at open time by FITQ integrity checks.
    const corrupt_path = try std.fmt.bufPrint(&pb, "{s}/malformed/corrupt_payload_byte.fitq", .{kit_root});
    if (fitq.File.open(gpa, io, corrupt_path, .{ .every = true, .why = &why })) |opened| {
        var f = opened;
        f.close(io);
        return error.TestUnexpectedResult;
    } else |err| {
        try t.expectEqual(@as(anyerror, error.TensorHashMismatch), err);
        try t.expect(std.mem.indexOf(u8, why.text(), "meta.tensor_sha256") != null);
        try t.expect(std.mem.indexOf(u8, why.text(), "does not match the parts") != null);
    }

    // 2. Truncated file: refused at open time by FITQ layout checks.
    why = .{};
    const trunc_path = try std.fmt.bufPrint(&pb, "{s}/malformed/truncated_64b.fitq", .{kit_root});
    if (fitq.File.open(gpa, io, trunc_path, .{ .every = true, .why = &why })) |opened| {
        var f = opened;
        f.close(io);
        return error.TestUnexpectedResult;
    } else |err| {
        try t.expectEqual(@as(anyerror, error.BadLayout), err);
        try t.expect(std.mem.indexOf(u8, why.text(), "runs out of the file") != null);
    }

    // 3. Missing meta.drafter.target.config_sha256: refused at open time by header signature check
    //    (or by pairDrafter if ever re-signed with the field still omitted).
    why = .{};
    const nocfg_path = try std.fmt.bufPrint(&pb, "{s}/malformed/missing_target_config_sha.fitq", .{kit_root});
    if (fitq.File.open(gpa, io, nocfg_path, .{ .every = true, .why = &why })) |opened| {
        var bad_f = opened;
        defer bad_f.close(io);
        why = .{};
        try t.expectError(error.DrafterTargetMismatch, validateFileWithWhy(gpa, &bad_f, Geometry.tiny_fixture, t1, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), "config_sha256") != null);
    } else |err| {
        try t.expectEqual(@as(anyerror, error.SignatureMismatch), err);
        try t.expect(std.mem.indexOf(u8, why.text(), "meta.signature") != null);
        try t.expect(std.mem.indexOf(u8, why.text(), "does not match the header") != null);
    }

    // 4 & 5. Valid drafter paired against wrong model_type or wrong config_sha256 target fails closed.
    const plain8_path = try std.fmt.bufPrint(&pb, "{s}/fixtures/plain8/drafter.fitq", .{kit_root});
    var valid_f = try fitq.File.open(gpa, io, plain8_path, .{ .every = true });
    defer valid_f.close(io);

    why = .{};
    const wrong_mt = try openKitTarget(gpa, io, kit_root, "malformed/wrong_target_model_type.fitq");
    try t.expectError(error.DrafterTargetMismatch, validateFileWithWhy(gpa, &valid_f, Geometry.tiny_fixture, wrong_mt, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "meta.drafter.target.model_type") != null);
    try t.expect(std.mem.indexOf(u8, why.text(), "'llama'") != null);

    why = .{};
    const wrong_cfg = try openKitTarget(gpa, io, kit_root, "malformed/wrong_target_config_sha.fitq");
    try t.expectError(error.DrafterTargetMismatch, validateFileWithWhy(gpa, &valid_f, Geometry.tiny_fixture, wrong_cfg, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "meta.drafter.target.config_sha256") != null);
}

test "dfly2_qsa_fitq_read: supported codes, Gemma norm classification, HC split guard, and 73-tensor byte budgets" {
    const t = std.testing;
    // Supported linear codes ONLY: plain8, t6, t4.
    try t.expectEqual(@as(?LinearCode, .plain8), LinearCode.parse("plain8"));
    try t.expectEqual(@as(?LinearCode, .t6), LinearCode.parse("t6"));
    try t.expectEqual(@as(?LinearCode, .t4), LinearCode.parse("t4"));
    for ([_][]const u8{ "plain6", "t2", "t2p5", "t3", "t3p5", "t5", "fp8", "bf16", "" }) |bad| {
        try t.expectEqual(@as(?LinearCode, null), LinearCode.parse(bad));
    }

    // Gemma +1.0 classification: 11 norm families true, gate and confidence_head strictly false.
    try t.expect(isGemmaNormName("norm.weight"));
    try t.expect(isGemmaNormName("mtp_fusion.enorm.weight"));
    try t.expect(isGemmaNormName("mtp_fusion.hnorm.weight"));
    try t.expect(isGemmaNormName("hidden_correction.hidden_norm.weight"));
    try t.expect(isGemmaNormName("hidden_correction.embed_norm.weight"));
    try t.expect(isGemmaNormName("hidden_correction.attention.q_norm.weight"));
    try t.expect(isGemmaNormName("hidden_correction.attention.k_norm.weight"));
    try t.expect(isGemmaNormName("layers.4.input_layernorm.weight"));
    try t.expect(isGemmaNormName("layers.4.post_attention_layernorm.weight"));
    try t.expect(isGemmaNormName("layers.4.self_attn.q_norm.weight"));
    try t.expect(isGemmaNormName("layers.4.self_attn.k_norm.weight"));
    try t.expect(!isGemmaNormName("mtp_fusion.gate"));
    try t.expect(!isGemmaNormName("confidence_head.proj.weight"));
    try t.expect(!isGemmaNormName("confidence_head.proj.bias"));

    // HC K=4096 column-split guard: illegal when rot_in > hidden (default t6/t4 rot_in=4096 on H=2048).
    try t.expect(canColumnSplitHc(1, 2048));
    try t.expect(canColumnSplitHc(2048, 2048));
    try t.expect(!canColumnSplitHc(4096, 2048));
    try t.expect(canColumnSplitHc(16, 16));
    try t.expect(!canColumnSplitHc(32, 16));
    try t.expect(!canColumnSplitHc(0, 2048));
    try t.expect(!canColumnSplitHc(3000, 2048));

    // Exact 73-tensor full-size Qwen4-35B-A3B budgets: packed storage vs steady-state runtime allocations.
    try t.expectEqual(@as(usize, 73), Geometry.qwen4_35b.expectedTensorCount());
    try t.expectEqual(@as(usize, 43), Geometry.qwen4_35b.expectedLinearCount());
    try t.expectEqual(@as(usize, 30), Geometry.qwen4_35b.expectedExactCount());

    const b_p8 = estimateRuntimeBudget(Geometry.qwen4_35b, .plain8, 16, 188, false);
    const b_t6 = estimateRuntimeBudget(Geometry.qwen4_35b, .t6, 16, 188, false);
    const b_t4 = estimateRuntimeBudget(Geometry.qwen4_35b, .t4, 16, 188, false);
    try t.expectEqual(@as(u64, 0), b_p8.vsum_bytes);
    try t.expectEqual(@as(u64, 0), b_p8.dense_kit_once_bytes);
    try t.expect(b_t6.vsum_bytes > 0 and b_t4.vsum_bytes == b_t6.vsum_bytes);
    try t.expect(b_t6.dense_kit_once_bytes == 12_582_912 and b_t4.dense_kit_once_bytes == 12_582_912);
    try t.expect(b_p8.packed_storage_bytes > b_t6.packed_storage_bytes);
    try t.expect(b_t6.packed_storage_bytes > b_t4.packed_storage_bytes);
    // Steady-state runtime device allocation always exceeds raw packed storage (scales/vsum/kit/FP32 norms).
    try t.expect(b_p8.steadyStateFitqBytes() > b_p8.packed_storage_bytes);
    try t.expect(b_t6.steadyStateFitqBytes() > b_t6.packed_storage_bytes);
    try t.expect(b_t4.steadyStateFitqBytes() > b_t4.packed_storage_bytes);
}

test "dfly2_qsa_fitq_read: converter header detection and embedded config extraction without sibling config.json" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;
    const kit_root = try compatKitRoot();

    var pb: [512]u8 = undefined;
    const tgt_path = try std.fmt.bufPrint(&pb, "{s}/target/qwen4_target_tier1.fitq", .{kit_root});
    var th = fitq.Header.read(gpa, io, tgt_path, null) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer th.deinit();
    try t.expect(!isDfly2QsaFitqMeta(th.head.meta));
    try t.expectEqual(@as(?[]const u8, null), embeddedConfigSlice(th.head.meta, th.head.text));

    for ([_][]const u8{ "fixtures/plain8", "fixtures/t6", "fixtures/t4", "fixtures/t6_rot16" }) |rel| {
        // Test BOTH folder path (no config.json on disk) and direct `.fitq` file path.
        const dir_path = try std.fmt.bufPrint(&pb, "{s}/{s}", .{ kit_root, rel });
        var dh = try fitq.Header.read(gpa, io, dir_path, null);
        defer dh.deinit();
        try t.expect(isDfly2QsaFitqMeta(dh.head.meta));
        const cfg_json = embeddedConfigSlice(dh.head.meta, dh.head.text) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.indexOf(u8, cfg_json, "\"DFly2QSADraftModel\"") != null);
        try t.expect(std.mem.indexOf(u8, cfg_json, "\"dfly2_qsa\"") != null);

        var fb: [512]u8 = undefined;
        const file_path = try std.fmt.bufPrint(&fb, "{s}/{s}/drafter.fitq", .{ kit_root, rel });
        var fh = try fitq.Header.read(gpa, io, file_path, null);
        defer fh.deinit();
        try t.expect(isDfly2QsaFitqMeta(fh.head.meta));
        const file_cfg = embeddedConfigSlice(fh.head.meta, fh.head.text) orelse return error.TestUnexpectedResult;
        try t.expectEqualStrings(cfg_json, file_cfg);
    }
}
