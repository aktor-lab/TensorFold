//! Strict BF16 safetensors loader for DFly2-QSA (`drafter_best.safetensors` / `model.safetensors`).
//! Enforces exact 73-tensor manifest, BF16 dtype, exact shapes, Gemma (+1.0) RMSNorm precomputation,
//! and pre-fused tiled BF16 linear weights for `glm_mm`. Fails closed on FITQ/ambiguous/stray layouts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mm = @import("dflash_mm.zig");
const cfg_mod = @import("dfly2_qsa_config.zig");
const capture = @import("dfly2_qsa_capture.zig");
const fitq_mod = @import("dfly2_qsa_fitq.zig");

pub const Config = cfg_mod.Config;

/// DFly2-QSA drafter linear representation: default BF16 `glm_mm` tiles or opt-in FITQ 1.0 dense matrices.
pub const Lin = union(enum) {
    bf16: mm.Tiled,
    fitq: fitq_mod.FitqLin,
};

/// Resolved checkpoint format in a DFly2-QSA drafter folder.
pub const CheckpointKind = enum {
    bf16,
    fitq,
};

/// Exact tensor count in `drafter_best.safetensors` (5 * 11 layer + 4 mtp_fusion + 1 norm + 11 hc + 2 conf).
pub const expected_tensor_count: usize = 73;

pub const TensorSpec = struct {
    name: []const u8,
    rows: usize,
    cols: usize, // 0 for 1-D vectors
    pub fn byteLen(s: TensorSpec) u64 {
        const elems: u64 = if (s.cols == 0) @intCast(s.rows) else @as(u64, @intCast(s.rows)) * @as(u64, @intCast(s.cols));
        return elems * 2; // BF16
    }
};

pub const LayerWeights = struct {
    in_norm: u64, // f32[2048] precomputed (1 + w)
    post_norm: u64, // f32[2048] precomputed (1 + w)
    q_norm: u64, // f32[256] precomputed (1 + w)
    k_norm: u64, // f32[256] precomputed (1 + w)
    qkv: Lin, // [9216, 2048] = q_proj[8192] | k_proj[512] | v_proj[512]
    o: Lin, // [2048, 4096]
    gate_up: Lin, // [12288, 2048] = gate_proj[6144] | up_proj[6144]
    down: Lin, // [2048, 6144]
};

pub const HcWeights = struct {
    hidden_norm: u64, // f32[2048] (1 + w)
    embed_norm: u64, // f32[2048] (1 + w)
    q_norm: u64, // f32[256] (1 + w)
    k_norm: u64, // f32[256] (1 + w)
    /// BF16-only pre-split left half (applied to h_norm once per block): [gate_h(2048) | up_h(2048) | q_in_h(4096)] x 2048.
    w_h: ?mm.Tiled = null,
    /// BF16-only pre-split right half (applied to e_norm per slot j=1..7): [gate_e(2048) | up_e(2048) | q_in_e(4096)] x 2048.
    w_e: ?mm.Tiled = null,
    /// FITQ-only unsplit `[gate(2048) | up(2048) | q_in(4096)] x 4096` applied to concatenated `[h_norm[j], e_norm]`.
    guq: ?fitq_mod.FitqLin = null,
    kv: Lin, // [1024, 2048] = k_in[512] | v_in[512]
    down: Lin, // [2048, 2048]
    o: Lin, // [2048, 4096]
};

pub const Weights = struct {
    buf: cuda.DeviceBuffer,
    fitq: ?*fitq_mod.FitqState = null,
    enorm: u64, // f32[2048] (1 + w)
    hnorm: u64, // f32[2048] (1 + w)
    eh_proj: Lin, // [2048, 4096]
    fusion_gate: u64, // bf16[2048]
    final_norm: u64, // f32[2048] (1 + w)
    layers: [5]LayerWeights,
    hc: HcWeights,
    conf_w: u64, // f32[2048]
    conf_b: f32, // scalar bias

    pub fn deinit(w: *Weights) void {
        if (w.fitq) |fs| fs.deinit();
        w.buf.free();
    }
};

const Ent = struct { off: u64, n: u64, rank: usize, shape: [2]usize };

pub const layout_align: u64 = 256;
pub const rope_half_dim: u64 = 32;
pub const mm_part_bytes: u64 = 16 << 20;

fn checkedMul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch return error.DFly2QSALayoutOverflow;
}

fn checkedMul3(a: u64, b: u64, c: u64) !u64 {
    return checkedMul(try checkedMul(a, b), c);
}

fn checkedMul4(a: u64, b: u64, c: u64, d: u64) !u64 {
    return checkedMul(try checkedMul3(a, b, c), d);
}

/// Checked alignment upward to `align_bytes` (power of two); fails closed on u64 overflow.
pub fn alignForwardChecked(bytes: u64, comptime align_bytes: u64) !u64 {
    comptime std.debug.assert(std.math.isPowerOfTwo(align_bytes));
    const mask = align_bytes - 1;
    const sum = std.math.add(u64, bytes, mask) catch return error.DFly2QSALayoutOverflow;
    return sum & ~mask;
}

/// Checked 256-byte-aligned bump layout allocator shared by sizing and runtime slicing
/// so `deviceWeightBytes` / `deviceScratchBytes` and GPU allocation slicing can never drift.
pub const Bump = struct {
    at: u64 = 0,
    cap: ?u64 = null,

    pub fn take(self: *Bump, bytes: u64) !u64 {
        const end = std.math.add(u64, self.at, bytes) catch return error.DFly2QSALayoutOverflow;
        if (self.cap) |limit| {
            if (end > limit) return error.DFly2QSALayoutOverflow;
        }
        const off = self.at;
        const aligned = try alignForwardChecked(bytes, layout_align);
        self.at = std.math.add(u64, self.at, aligned) catch return error.DFly2QSALayoutOverflow;
        return off;
    }
};

/// Single source of truth for DFly2-QSA shared device scratch offsets and total byte size.
/// Used identically by `deviceScratchBytes` (memory planning) and `Drafter.load` (slicing).
pub const ScratchLayout = struct {
    verify_topk: u64,
    verify_counts: u64,
    verify_hidden: u64,
    inv_freq: u64,
    mask_embed: u64,
    prev_h_batch: u64,
    slot0_cat: u64,
    eh_out: u64,
    hidden: u64,
    norm_in: u64,
    hidden_pre: u64,
    h_norm: u64,
    cos32: u64,
    sin32: u64,
    qkv_out: u64,
    q8: u64,
    gate8: u64,
    attn8: u64,
    o_in8: u64,
    kloc8: u64,
    vloc8: u64,
    gu_out: u64,
    mlp_mid: u64,
    hc_kv_raw: u64,
    hc_kloc: u64,
    hc_vloc: u64,
    h_proj_all: u64,
    e_norm: u64,
    e_proj: u64,
    hc_swi: u64,
    hc_down: u64,
    hc_q1: u64,
    hc_attn_out: u64,
    hc_o_out: u64,
    hc_h: u64,
    draft_logits: u64,
    mm_part: u64,
    dev_ids: u64,
    dev_pos: u64,
    dev_kv_ptrs: u64,
    dev_idx_ptrs: u64,
    dev_cnt_ptrs: u64,
    dev_tok_out: u64,
    dev_conf_out: u64,
    dev_gate: u64,
    total_bytes: u64,

    pub fn compute(cfg: Config, max_bs: usize, cap: ?u64) !ScratchLayout {
        if (max_bs == 0) return error.DFly2QSALayoutOverflow;
        const b: u64 = @intCast(max_bs);
        const rows = try checkedMul(b, @as(u64, cfg.block_size));
        const h: u64 = cfg.hidden;
        const inter: u64 = cfg.intermediate;
        const hc_i: u64 = cfg.hidden_correction_intermediate_size;
        const qw: u64 = @intCast(cfg.queryWidth());
        const kvw: u64 = @intCast(cfg.kvWidth());
        const qkv_w: u64 = @intCast(cfg.fusedQkvWidth());
        const vocab: u64 = cfg.vocab;
        const layers: u64 = cfg.layers;
        const max_sel: u64 = @intCast(capture.max_selected);
        const proposals: u64 = @intCast(capture.num_proposals);
        const hc_proj_w = std.math.add(u64, try checkedMul(2, hc_i), qw) catch return error.DFly2QSALayoutOverflow;

        var bump: Bump = .{ .cap = cap };
        const lay: ScratchLayout = .{
            .verify_topk = try bump.take(try checkedMul4(layers, rows, max_sel, 4)),
            .verify_counts = try bump.take(try checkedMul3(layers, rows, 4)),
            .verify_hidden = try bump.take(try checkedMul3(rows, h, 2)),
            .inv_freq = try bump.take(try checkedMul(rope_half_dim, 4)),
            .mask_embed = try bump.take(try checkedMul(h, 2)),
            .prev_h_batch = try bump.take(try checkedMul3(b, h, 2)),
            .slot0_cat = try bump.take(try checkedMul3(b, try checkedMul(2, h), 2)),
            .eh_out = try bump.take(try checkedMul3(b, h, 2)),
            .hidden = try bump.take(try checkedMul3(rows, h, 2)),
            .norm_in = try bump.take(try checkedMul3(rows, h, 2)),
            .hidden_pre = try bump.take(try checkedMul3(rows, h, 2)),
            .h_norm = try bump.take(try checkedMul3(rows, h, 2)),
            .cos32 = try bump.take(try checkedMul3(rows, rope_half_dim, 4)),
            .sin32 = try bump.take(try checkedMul3(rows, rope_half_dim, 4)),
            .qkv_out = try bump.take(try checkedMul3(rows, qkv_w, 2)),
            .q8 = try bump.take(try checkedMul3(rows, qw, 2)),
            .gate8 = try bump.take(try checkedMul3(rows, qw, 2)),
            .attn8 = try bump.take(try checkedMul3(rows, qw, 2)),
            .o_in8 = try bump.take(try checkedMul3(rows, qw, 2)),
            .kloc8 = try bump.take(try checkedMul3(rows, kvw, 2)),
            .vloc8 = try bump.take(try checkedMul3(rows, kvw, 2)),
            .gu_out = try bump.take(try checkedMul3(rows, try checkedMul(2, inter), 2)),
            .mlp_mid = try bump.take(try checkedMul3(rows, inter, 2)),
            .hc_kv_raw = try bump.take(try checkedMul3(rows, try checkedMul(2, kvw), 2)),
            .hc_kloc = try bump.take(try checkedMul3(rows, kvw, 2)),
            .hc_vloc = try bump.take(try checkedMul3(rows, kvw, 2)),
            .h_proj_all = try bump.take(try checkedMul3(rows, hc_proj_w, 2)),
            .e_norm = try bump.take(try checkedMul3(b, h, 2)),
            .e_proj = try bump.take(try checkedMul3(b, hc_proj_w, 2)),
            .hc_swi = try bump.take(try checkedMul3(b, hc_i, 2)),
            .hc_down = try bump.take(try checkedMul3(b, h, 2)),
            .hc_q1 = try bump.take(try checkedMul3(b, qw, 2)),
            .hc_attn_out = try bump.take(try checkedMul3(b, qw, 2)),
            .hc_o_out = try bump.take(try checkedMul3(b, h, 2)),
            .hc_h = try bump.take(try checkedMul3(b, h, 2)),
            .draft_logits = try bump.take(try checkedMul3(b, vocab, 2)),
            .mm_part = try bump.take(mm_part_bytes),
            .dev_ids = try bump.take(try checkedMul(b, 4)),
            .dev_pos = try bump.take(try checkedMul(b, 4)),
            .dev_kv_ptrs = try bump.take(try checkedMul4(layers, 2, b, 8)),
            .dev_idx_ptrs = try bump.take(try checkedMul3(layers, b, 8)),
            .dev_cnt_ptrs = try bump.take(try checkedMul3(layers, b, 8)),
            .dev_tok_out = try bump.take(try checkedMul3(proposals, b, 4)),
            .dev_conf_out = try bump.take(try checkedMul3(proposals, b, 4)),
            .dev_gate = try bump.take(6 * 4),
            .total_bytes = bump.at,
        };
        if (cap) |limit| {
            if (lay.total_bytes > limit) return error.DFly2QSALayoutOverflow;
        }
        return lay;
    }
};

/// Exact BF16 weight allocation bytes on device (aligned 256B per tensor + FP32 precomputed Gemma norms).
/// Uses the same checked `Bump` allocator as `Uploader` in `loadWeights`.
pub fn deviceWeightBytesChecked(cfg: Config) !u64 {
    const h: u64 = cfg.hidden;
    const inter: u64 = cfg.intermediate;
    const qkv_n: u64 = @intCast(cfg.fusedQkvWidth()); // 9216
    const q_w: u64 = @intCast(cfg.queryWidth()); // 4096
    const kv_w: u64 = @intCast(cfg.kvWidth()); // 512
    const hc_i: u64 = cfg.hidden_correction_intermediate_size; // 2048
    const hd: u64 = cfg.head_dim;
    const hc_proj_w = std.math.add(u64, try checkedMul(2, hc_i), q_w) catch return error.DFly2QSALayoutOverflow;

    var bump: Bump = .{};
    // Slot0 fusion + final norm + conf head (exact Uploader order):
    _ = try bump.take(try checkedMul(h, 4)); // enorm
    _ = try bump.take(try checkedMul(h, 4)); // hnorm
    _ = try bump.take(try checkedMul3(h, try checkedMul(2, h), 2)); // eh_proj
    _ = try bump.take(try checkedMul(h, 2)); // fusion_gate
    _ = try bump.take(try checkedMul(h, 4)); // final_norm
    _ = try bump.take(try checkedMul(h, 4)); // conf_w
    // 5 trunk layers:
    for (0..cfg.layers) |_| {
        _ = try bump.take(try checkedMul(h, 4)); // in_norm
        _ = try bump.take(try checkedMul(h, 4)); // post_norm
        _ = try bump.take(try checkedMul(hd, 4)); // q_norm
        _ = try bump.take(try checkedMul(hd, 4)); // k_norm
        _ = try bump.take(try checkedMul3(qkv_n, h, 2)); // qkv
        _ = try bump.take(try checkedMul3(h, q_w, 2)); // o
        _ = try bump.take(try checkedMul3(try checkedMul(2, inter), h, 2)); // gate_up
        _ = try bump.take(try checkedMul3(h, inter, 2)); // down
    }
    // HiddenStatesCorrectionQSA:
    _ = try bump.take(try checkedMul(h, 4)); // hidden_norm
    _ = try bump.take(try checkedMul(h, 4)); // embed_norm
    _ = try bump.take(try checkedMul(hd, 4)); // q_norm
    _ = try bump.take(try checkedMul(hd, 4)); // k_norm
    _ = try bump.take(try checkedMul3(hc_proj_w, h, 2)); // w_h
    _ = try bump.take(try checkedMul3(hc_proj_w, h, 2)); // w_e
    _ = try bump.take(try checkedMul3(try checkedMul(2, kv_w), h, 2)); // kv
    _ = try bump.take(try checkedMul3(h, hc_i, 2)); // down
    _ = try bump.take(try checkedMul3(h, q_w, 2)); // o
    return bump.at;
}

pub fn deviceWeightBytes(cfg: Config) u64 {
    return deviceWeightBytesChecked(cfg) catch unreachable;
}

/// Exact device bytes for DFly2-QSA non-linear exact tensors (FP32 Gemma norms + FP32 conf_w + BF16 fusion_gate).
/// Used by the opt-in FITQ loader to size `Weights.buf` with the exact same `Bump` alignment as `Uploader`.
pub fn deviceExactBytesChecked(cfg: Config) !u64 {
    const h: u64 = cfg.hidden;
    const hd: u64 = cfg.head_dim;
    var bump: Bump = .{};
    _ = try bump.take(try checkedMul(h, 4)); // enorm
    _ = try bump.take(try checkedMul(h, 4)); // hnorm
    _ = try bump.take(try checkedMul(h, 2)); // fusion_gate
    _ = try bump.take(try checkedMul(h, 4)); // final_norm
    _ = try bump.take(try checkedMul(h, 4)); // conf_w
    for (0..cfg.layers) |_| {
        _ = try bump.take(try checkedMul(h, 4)); // in_norm
        _ = try bump.take(try checkedMul(h, 4)); // post_norm
        _ = try bump.take(try checkedMul(hd, 4)); // q_norm
        _ = try bump.take(try checkedMul(hd, 4)); // k_norm
    }
    _ = try bump.take(try checkedMul(h, 4)); // hc.hidden_norm
    _ = try bump.take(try checkedMul(h, 4)); // hc.embed_norm
    _ = try bump.take(try checkedMul(hd, 4)); // hc.q_norm
    _ = try bump.take(try checkedMul(hd, 4)); // hc.k_norm
    return bump.at;
}

/// Checked shared engine scratch bytes for DFly2-QSA at `max_bs` concurrent streams (no persistent drafter KV!).
pub fn deviceScratchBytesFor(cfg: Config, max_bs: usize) !u64 {
    return (try ScratchLayout.compute(cfg, max_bs, null)).total_bytes;
}

/// Shared engine scratch bytes for DFly2-QSA at `max_bs` concurrent streams (no persistent drafter KV!).
pub fn deviceScratchBytes(max_bs: usize) u64 {
    return deviceScratchBytesFor(.{}, max_bs) catch unreachable;
}

/// Total device bytes reserved at startup for DFly2-QSA BF16 (used by `cuda_solo_fit.zig`).
pub fn deviceBytes(max_bs: usize) u64 {
    return deviceWeightBytes(.{}) + deviceScratchBytes(max_bs);
}

/// Classify a DFly2-QSA checkpoint folder (or direct `.fitq` file path) with optional `fitq_mode`:
/// - `null` (default auto): `.fitq` loads as FITQ, `.safetensors` loads as BF16, mixed folder refused.
/// - `true` (`TF_DFLY2_FITQ=1`): requires `.fitq` (refuses BF16-only folders).
/// - `false` (`TF_DFLY2_FITQ=0`): requires BF16 (refuses `.fitq` checkpoints).
pub fn resolveCheckpointKind(io: std.Io, dir: []const u8, fitq_mode: ?bool) !CheckpointKind {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch |err| switch (err) {
        error.NotDir => {
            if (std.mem.endsWith(u8, dir, core.fitq.file_extension)) {
                std.Io.Dir.cwd().access(io, dir, .{}) catch return error.DFly2QSAMissingWeights;
                if (fitq_mode == false) {
                    std.log.err("dfly2-qsa: {s} is a .fitq drafter; TF_DFLY2_FITQ=0 refused FITQ loading", .{dir});
                    return error.DFly2QSAFitqOptInRequired;
                }
                return .fitq;
            }
            return error.DFly2QSAMissingWeights;
        },
        else => return err,
    };
    defer d.close(io);

    const has_fitq = try core.fitq.present(io, dir);
    const has_model = exists(&d, io, "model.safetensors");
    const has_best = exists(&d, io, "drafter_best.safetensors");
    const has_st = has_model or has_best;

    if (has_fitq and has_st) {
        std.log.err("dfly2-qsa: {s} holds both .fitq and .safetensors weights; refusing ambiguous checkpoint folder", .{dir});
        return error.DFly2QSAAmbiguousCheckpoint;
    }
    if (has_fitq) {
        if (fitq_mode == false) {
            std.log.err("dfly2-qsa: {s} contains a .fitq drafter; TF_DFLY2_FITQ=0 refused FITQ loading", .{dir});
            return error.DFly2QSAFitqOptInRequired;
        }
        return .fitq;
    }
    if (fitq_mode == true) {
        std.log.err("dfly2-qsa: TF_DFLY2_FITQ=1 requested FITQ drafter loading, but {s} contains no .fitq file (no fallback to BF16)", .{dir});
        return error.DFly2QSAFitqMissing;
    }
    if (has_model and has_best) {
        std.log.err("dfly2-qsa: {s} holds both model.safetensors and drafter_best.safetensors", .{dir});
        return error.DFly2QSAAmbiguousCheckpoint;
    }
    if (!has_st) return error.DFly2QSAMissingWeights;
    return .bf16;
}

/// Resolve the single BF16 safetensors weights file in `dir`.
/// Fails closed if a `.fitq` file is present or if both safetensors filenames exist.
pub fn resolveSafetensorsPath(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    if (try resolveCheckpointKind(io, dir, false) != .bf16) return error.DFly2QSAFitqOptInRequired;
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    const fname = if (exists(&d, io, "model.safetensors")) "model.safetensors" else "drafter_best.safetensors";
    return std.fs.path.join(gpa, &.{ dir, fname });
}

fn exists(d: *std.Io.Dir, io: std.Io, name: []const u8) bool {
    d.access(io, name, .{}) catch return false;
    return true;
}

/// Convert raw BF16 vector bytes to FP32 with Gemma `+1.0` RMSNorm offset (refusing non-finite values).
pub fn decodeGemmaNormF32(gpa: std.mem.Allocator, bf16_bytes: []const u8, add_one: bool) ![]f32 {
    if (bf16_bytes.len % 2 != 0) return error.DFly2QSABadTensorShape;
    const count = bf16_bytes.len / 2;
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    for (0..count) |i| {
        const bits = std.mem.readInt(u16, bf16_bytes[2 * i ..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(val)) return error.DFly2QSANonFiniteWeight;
        out[i] = if (add_one) val + 1.0 else val;
    }
    return out;
}

/// Validate that a parsed safetensors header contains the exact 73 BF16 DFly2-QSA tensors and no strays.
pub fn validateHeader(arena: std.mem.Allocator, json: []const u8, data_len: u64, ents: *std.StringHashMap(Ent)) !void {
    const names = try core.safetensors.parseHeader(arena, json, std.math.cast(usize, data_len) orelse return error.DFly2QSABadHeader);
    if (names.count() != expected_tensor_count) {
        std.log.err("dfly2-qsa: expected {d} tensors in safetensors header, found {d}", .{ expected_tensor_count, names.count() });
        return error.DFly2QSATensorCount;
    }
    for (names.keys(), names.values()) |name, e| {
        if (e.dtype != .bf16) {
            std.log.err("dfly2-qsa: tensor {s} dtype is {t}, expected bf16", .{ name, e.dtype });
            return error.DFly2QSANotBf16;
        }
        if (e.rank == 0 or e.rank > 2) return error.DFly2QSABadTensorShape;
        try ents.put(name, .{
            .off = @intCast(8 + json.len + e.begin),
            .n = @intCast(e.end - e.begin),
            .rank = e.rank,
            .shape = .{ e.shape[0], if (e.rank == 2) e.shape[1] else 0 },
        });
    }
    // Check every expected tensor name and exact shape.
    try requireTensor(ents, "mtp_fusion.enorm.weight", 2048, 0);
    try requireTensor(ents, "mtp_fusion.hnorm.weight", 2048, 0);
    try requireTensor(ents, "mtp_fusion.eh_proj.weight", 2048, 4096);
    try requireTensor(ents, "mtp_fusion.gate", 2048, 0);
    try requireTensor(ents, "norm.weight", 2048, 0);
    try requireTensor(ents, "confidence_head.proj.weight", 1, 2048);
    try requireTensor(ents, "confidence_head.proj.bias", 1, 0);
    try requireTensor(ents, "hidden_correction.hidden_norm.weight", 2048, 0);
    try requireTensor(ents, "hidden_correction.embed_norm.weight", 2048, 0);
    try requireTensor(ents, "hidden_correction.gate_proj.weight", 2048, 4096);
    try requireTensor(ents, "hidden_correction.up_proj.weight", 2048, 4096);
    try requireTensor(ents, "hidden_correction.down_proj.weight", 2048, 2048);
    try requireTensor(ents, "hidden_correction.attention.q_in.weight", 4096, 4096);
    try requireTensor(ents, "hidden_correction.attention.k_in.weight", 512, 2048);
    try requireTensor(ents, "hidden_correction.attention.v_in.weight", 512, 2048);
    try requireTensor(ents, "hidden_correction.attention.q_norm.weight", 256, 0);
    try requireTensor(ents, "hidden_correction.attention.k_norm.weight", 256, 0);
    try requireTensor(ents, "hidden_correction.attention.o_proj.weight", 2048, 4096);
    var buf: [96]u8 = undefined;
    for (0..5) |li| {
        try requireTensor(ents, try layerName(&buf, li, "input_layernorm.weight"), 2048, 0);
        try requireTensor(ents, try layerName(&buf, li, "post_attention_layernorm.weight"), 2048, 0);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.q_norm.weight"), 256, 0);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.k_norm.weight"), 256, 0);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.q_proj.weight"), 8192, 2048);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.k_proj.weight"), 512, 2048);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.v_proj.weight"), 512, 2048);
        try requireTensor(ents, try layerName(&buf, li, "self_attn.o_proj.weight"), 2048, 4096);
        try requireTensor(ents, try layerName(&buf, li, "mlp.gate_proj.weight"), 6144, 2048);
        try requireTensor(ents, try layerName(&buf, li, "mlp.up_proj.weight"), 6144, 2048);
        try requireTensor(ents, try layerName(&buf, li, "mlp.down_proj.weight"), 2048, 6144);
    }
}

fn requireTensor(ents: *const std.StringHashMap(Ent), name: []const u8, r: usize, c: usize) !void {
    const e = ents.get(name) orelse {
        std.log.err("dfly2-qsa: missing required tensor {s}", .{name});
        return error.DFly2QSAMissingTensor;
    };
    const want_rank: usize = if (c == 0) 1 else 2;
    const want_bytes: u64 = (if (c == 0) @as(u64, @intCast(r)) else @as(u64, @intCast(r)) * @as(u64, @intCast(c))) * 2;
    if (e.rank != want_rank or e.shape[0] != r or e.shape[1] != c or e.n != want_bytes) {
        std.log.err("dfly2-qsa: tensor {s} has shape [{d},{d}] ({d}B), expected [{d},{d}] ({d}B)", .{ name, e.shape[0], e.shape[1], e.n, r, c, want_bytes });
        return error.DFly2QSABadTensorShape;
    }
}

fn layerName(b: *[96]u8, li: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ li, suffix });
}

const Uploader = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    ents: *const std.StringHashMap(Ent),
    scratch: std.ArrayList(u8) = .empty,
    w: *cuda.DeviceBuffer,
    tmp: *cuda.DeviceBuffer,
    mk: *const mm.Kernels,
    stream: cuda.Stream,
    bump: Bump,

    fn alloc(u: *Uploader, bytes: u64) !u64 {
        const off = try u.bump.take(bytes);
        return u.w.ptr + off;
    }

    fn readRaw(u: *Uploader, name: []const u8) ![]const u8 {
        const e = u.ents.get(name) orelse return error.DFly2QSAMissingTensor;
        try u.scratch.resize(u.gpa, @intCast(e.n));
        if (@as(u64, try u.file.readPositionalAll(u.io, u.scratch.items, e.off)) != e.n) return error.DFly2QSABadHeader;
        return u.scratch.items;
    }

    fn uploadRawBf16(u: *Uploader, name: []const u8) !u64 {
        const raw = try u.readRaw(name);
        const dst = try u.alloc(@intCast(raw.len));
        try u.w.upload(@intCast(dst - u.w.ptr), raw);
        return dst;
    }

    fn uploadNormF32(u: *Uploader, name: []const u8, add_one: bool) !u64 {
        const raw = try u.readRaw(name);
        const vals = try decodeGemmaNormF32(u.gpa, raw, add_one);
        defer u.gpa.free(vals);
        const bytes = std.mem.sliceAsBytes(vals);
        const dst = try u.alloc(@intCast(bytes.len));
        try u.w.upload(@intCast(dst - u.w.ptr), bytes);
        return dst;
    }

    fn uploadTiledStack(u: *Uploader, names: []const []const u8, rows: []const usize, k: usize) !mm.Tiled {
        var total_n: usize = 0;
        for (names, rows) |name, r| {
            const raw = try u.readRaw(name);
            if (raw.len != r * k * 2) return error.DFly2QSABadTensorShape;
            try u.tmp.upload(total_n * k * 2, raw);
            total_n += r;
        }
        const dst = try u.alloc(@as(u64, @intCast(total_n)) * @as(u64, @intCast(k)) * 2);
        try mm.tile(u.mk, u.stream, u.tmp.ptr, dst, total_n, k);
        try u.stream.synchronize();
        return .{ .w = dst, .n = total_n, .k = k };
    }

    /// Split `[N, 2*H]` matrices along K into `[N, H]` left (col_half=0) or right (col_half=1) halves and tile.
    fn uploadTiledHalfStack(u: *Uploader, names: []const []const u8, rows: []const usize, h: usize, col_half: usize) !mm.Tiled {
        var total_n: usize = 0;
        const row_in_bytes = 2 * h * 2;
        const half_bytes = h * 2;
        const half_off = col_half * half_bytes;
        var packed_half: std.ArrayList(u8) = .empty;
        defer packed_half.deinit(u.gpa);
        for (names, rows) |name, r| {
            const raw = try u.readRaw(name);
            if (raw.len != r * row_in_bytes) return error.DFly2QSABadTensorShape;
            try packed_half.resize(u.gpa, r * half_bytes);
            for (0..r) |ri| {
                @memcpy(
                    packed_half.items[ri * half_bytes ..][0..half_bytes],
                    raw[ri * row_in_bytes + half_off ..][0..half_bytes],
                );
            }
            try u.tmp.upload(total_n * half_bytes, packed_half.items);
            total_n += r;
        }
        const dst = try u.alloc(@as(u64, @intCast(total_n)) * @as(u64, @intCast(half_bytes)));
        try mm.tile(u.mk, u.stream, u.tmp.ptr, dst, total_n, h);
        try u.stream.synchronize();
        return .{ .w = dst, .n = total_n, .k = h };
    }
};

/// Load and validate all 73 BF16 tensors from `dir` onto `d` (precomputing Gemma +1.0 norms & fused tiles).
pub fn loadWeights(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    mk: *const mm.Kernels,
    dir: []const u8,
    cfg: Config,
) !Weights {
    const path = try resolveSafetensorsPath(gpa, io, dir);
    defer gpa.free(path);
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = try file.length(io);
    var lenb: [8]u8 = undefined;
    if (size < 8 or try file.readPositionalAll(io, &lenb, 0) != 8) return error.DFly2QSABadHeader;
    const hlen = core.safetensors.headerSize(std.mem.readInt(u64, &lenb, .little), size) catch return error.DFly2QSABadHeader;
    if (hlen > 2 << 20) return error.DFly2QSABadHeader;

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const hdr_text = try arena.allocator().alloc(u8, hlen);
    if (try file.readPositionalAll(io, hdr_text, 8) != hlen) return error.DFly2QSABadHeader;

    var ents = std.StringHashMap(Ent).init(gpa);
    defer ents.deinit();
    try validateHeader(arena.allocator(), hdr_text, size - 8 - @as(u64, hlen), &ents);

    var wbuf = try cuda.DeviceBuffer.alloc(d, @intCast(try deviceWeightBytesChecked(cfg)));
    errdefer wbuf.free();
    // Largest stacked linear is gate_up: [12288, 2048] bf16 = 50,331,648 B.
    var tmp = try cuda.DeviceBuffer.alloc(d, 2 * @as(usize, cfg.intermediate) * @as(usize, cfg.hidden) * 2);
    defer tmp.free();

    var up: Uploader = .{
        .gpa = gpa,
        .io = io,
        .file = file,
        .ents = &ents,
        .w = &wbuf,
        .tmp = &tmp,
        .mk = mk,
        .stream = stream,
        .bump = .{ .cap = @as(u64, @intCast(wbuf.len)) },
    };
    defer up.scratch.deinit(gpa);

    const h: usize = cfg.hidden;
    const inter: usize = cfg.intermediate;
    const hc_i: usize = cfg.hidden_correction_intermediate_size;
    const qw: usize = cfg.queryWidth();
    const kvw: usize = cfg.kvWidth();

    var out: Weights = undefined;
    out.buf = wbuf;
    out.fitq = null;
    out.enorm = try up.uploadNormF32("mtp_fusion.enorm.weight", true);
    out.hnorm = try up.uploadNormF32("mtp_fusion.hnorm.weight", true);
    out.eh_proj = .{ .bf16 = try up.uploadTiledStack(&.{"mtp_fusion.eh_proj.weight"}, &.{h}, 2 * h) };
    out.fusion_gate = try up.uploadRawBf16("mtp_fusion.gate");
    out.final_norm = try up.uploadNormF32("norm.weight", true);

    // Confidence head (D0c): weight [1, 2048] FP32 (NOT +1.0) + scalar bias FP32.
    out.conf_w = try up.uploadNormF32("confidence_head.proj.weight", false);
    const cb_raw = try up.readRaw("confidence_head.proj.bias");
    const cb_vals = try decodeGemmaNormF32(gpa, cb_raw, false);
    defer gpa.free(cb_vals);
    out.conf_b = cb_vals[0];

    var nb: [3][96]u8 = undefined;
    for (&out.layers, 0..) |*lw, li| {
        lw.in_norm = try up.uploadNormF32(try layerName(&nb[0], li, "input_layernorm.weight"), true);
        lw.post_norm = try up.uploadNormF32(try layerName(&nb[0], li, "post_attention_layernorm.weight"), true);
        lw.q_norm = try up.uploadNormF32(try layerName(&nb[0], li, "self_attn.q_norm.weight"), true);
        lw.k_norm = try up.uploadNormF32(try layerName(&nb[0], li, "self_attn.k_norm.weight"), true);
        lw.qkv = .{ .bf16 = try up.uploadTiledStack(
            &.{
                try layerName(&nb[0], li, "self_attn.q_proj.weight"),
                try layerName(&nb[1], li, "self_attn.k_proj.weight"),
                try layerName(&nb[2], li, "self_attn.v_proj.weight"),
            },
            &.{ cfg.qProjWidth(), kvw, kvw },
            h,
        ) };
        lw.o = .{ .bf16 = try up.uploadTiledStack(&.{try layerName(&nb[0], li, "self_attn.o_proj.weight")}, &.{h}, qw) };
        lw.gate_up = .{ .bf16 = try up.uploadTiledStack(
            &.{
                try layerName(&nb[0], li, "mlp.gate_proj.weight"),
                try layerName(&nb[1], li, "mlp.up_proj.weight"),
            },
            &.{ inter, inter },
            h,
        ) };
        lw.down = .{ .bf16 = try up.uploadTiledStack(&.{try layerName(&nb[0], li, "mlp.down_proj.weight")}, &.{h}, inter) };
    }

    // HiddenStatesCorrectionQSA: pre-split [gate, up, q_in] left/right halves along K=4096 -> [8192, 2048].
    out.hc = .{
        .hidden_norm = try up.uploadNormF32("hidden_correction.hidden_norm.weight", true),
        .embed_norm = try up.uploadNormF32("hidden_correction.embed_norm.weight", true),
        .q_norm = try up.uploadNormF32("hidden_correction.attention.q_norm.weight", true),
        .k_norm = try up.uploadNormF32("hidden_correction.attention.k_norm.weight", true),
        .w_h = try up.uploadTiledHalfStack(&[_][]const u8{
            "hidden_correction.gate_proj.weight",
            "hidden_correction.up_proj.weight",
            "hidden_correction.attention.q_in.weight",
        }, &[_]usize{ hc_i, hc_i, qw }, h, 0),
        .w_e = try up.uploadTiledHalfStack(&[_][]const u8{
            "hidden_correction.gate_proj.weight",
            "hidden_correction.up_proj.weight",
            "hidden_correction.attention.q_in.weight",
        }, &[_]usize{ hc_i, hc_i, qw }, h, 1),
        .guq = null,
        .kv = .{ .bf16 = try up.uploadTiledStack(
            &.{ "hidden_correction.attention.k_in.weight", "hidden_correction.attention.v_in.weight" },
            &.{ kvw, kvw },
            h,
        ) },
        .down = .{ .bf16 = try up.uploadTiledStack(&.{"hidden_correction.down_proj.weight"}, &.{h}, hc_i) },
        .o = .{ .bf16 = try up.uploadTiledStack(&.{"hidden_correction.attention.o_proj.weight"}, &.{h}, qw) },
    };

    return out;
}

test "dfly2_qsa_load: Gemma +1.0 norm decoding handles zero/negative/positive weights and refuses NaN" {
    const t = std.testing;
    // BF16: 0.0 -> 0x0000, -0.5 -> 0xBF00, 0.25 -> 0x3E80
    const raw = [_]u8{ 0x00, 0x00, 0x00, 0xBF, 0x80, 0x3E };
    const gemma = try decodeGemmaNormF32(t.allocator, &raw, true);
    defer t.allocator.free(gemma);
    try t.expectApproxEqAbs(@as(f32, 1.0), gemma[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), gemma[1], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.25), gemma[2], 1e-6);

    const plain = try decodeGemmaNormF32(t.allocator, &raw, false);
    defer t.allocator.free(plain);
    try t.expectApproxEqAbs(@as(f32, 0.0), plain[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.5), plain[1], 1e-6);

    // BF16 NaN: 0x7FC0
    const nan_raw = [_]u8{ 0xC0, 0x7F };
    try t.expectError(error.DFly2QSANonFiniteWeight, decodeGemmaNormF32(t.allocator, &nan_raw, true));
}

test "dfly2_qsa_load: shared Bump and ScratchLayout exact bounds across c1/4/8/16/64 and undersized rejection" {
    const t = std.testing;
    const wb = try deviceWeightBytesChecked(.{});
    try t.expectEqual(@as(u64, 763_510_784), wb);
    try t.expectEqual(wb, deviceWeightBytes(.{}));

    const expected = [_]struct { bs: usize, bytes: u64 }{
        .{ .bs = 1, .bytes = 18_728_704 },
        .{ .bs = 4, .bytes = 24_564_736 },
        .{ .bs = 8, .bytes = 32_346_112 },
        .{ .bs = 16, .bytes = 47_909_376 },
        .{ .bs = 64, .bytes = 141_289_728 },
    };
    for (expected) |tc| {
        const total = try deviceScratchBytesFor(.{}, tc.bs);
        try t.expectEqual(tc.bytes, total);
        try t.expectEqual(tc.bytes, deviceScratchBytes(tc.bs));
        const lay = try ScratchLayout.compute(.{}, tc.bs, total);
        try t.expectEqual(total, lay.total_bytes);
        try t.expectEqual(@as(u64, 0), lay.attn8 % layout_align);
        try t.expectEqual(@as(u64, 0), lay.hc_kv_raw % layout_align);
        try t.expectEqual(@as(u64, 0), lay.hc_o_out % layout_align);
        try t.expect(lay.attn8 > lay.gate8 and lay.o_in8 > lay.attn8);
        try t.expect(lay.hc_kv_raw > lay.mlp_mid and lay.hc_kloc > lay.hc_kv_raw);
        try t.expect(lay.hc_o_out > lay.hc_attn_out and lay.hc_h > lay.hc_o_out);
        try t.expectError(error.DFly2QSALayoutOverflow, ScratchLayout.compute(.{}, tc.bs, total - 1));
    }
    // Former undercounted caps must fail closed with DFly2QSALayoutOverflow.
    try t.expectError(error.DFly2QSALayoutOverflow, ScratchLayout.compute(.{}, 16, 47_599_616));
    try t.expectError(error.DFly2QSALayoutOverflow, ScratchLayout.compute(.{}, 64, 136_921_088));
    try t.expectError(error.DFly2QSALayoutOverflow, ScratchLayout.compute(.{}, 0, null));
}

test "dfly2_qsa_load: resolveCheckpointKind enforces explicit FITQ opt-in and rejects ambiguous folders" {
    const t = std.testing;
    const io = t.io;
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;

    // Exact non-linear device byte calculation is consistent and strictly smaller than full BF16 weights.
    const exact_b = try deviceExactBytesChecked(.{});
    try t.expectEqual(@as(u64, 16 * 8192 + 12 * 1024 + 4096), exact_b);
    try t.expect(exact_b < deviceWeightBytes(.{}));

    // 1. BF16-only folder: succeeds when opt-in is false, refuses silent fallback when opt-in is true.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "drafter_best.safetensors", .data = "" });
        var buf: [128]u8 = undefined;
        const dir_path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try t.expectEqual(CheckpointKind.bf16, try resolveCheckpointKind(io, dir_path, false));
        try t.expectError(error.DFly2QSAFitqMissing, resolveCheckpointKind(io, dir_path, true));
    }
    // 2. FITQ-only folder: refuses without opt-in, succeeds with opt-in.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "drafter.fitq", .data = "" });
        var buf: [128]u8 = undefined;
        const dir_path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try t.expectError(error.DFly2QSAFitqOptInRequired, resolveCheckpointKind(io, dir_path, false));
        try t.expectEqual(CheckpointKind.fitq, try resolveCheckpointKind(io, dir_path, true));
    }
    // 3. Mixed FITQ + safetensors folder: ALWAYS refused regardless of opt-in.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "drafter.fitq", .data = "" });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "" });
        var buf: [128]u8 = undefined;
        const dir_path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try t.expectError(error.DFly2QSAAmbiguousCheckpoint, resolveCheckpointKind(io, dir_path, false));
        try t.expectError(error.DFly2QSAAmbiguousCheckpoint, resolveCheckpointKind(io, dir_path, true));
    }
    // 4. Multiple .fitq files: refused by core.fitq.present as AmbiguousFitqFolder.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "a.fitq", .data = "" });
        try tmp.dir.writeFile(io, .{ .sub_path = "b.fitq", .data = "" });
        var buf: [128]u8 = undefined;
        const dir_path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try t.expectError(error.AmbiguousFitqFolder, resolveCheckpointKind(io, dir_path, true));
    }
    // 5. Direct `.fitq` file path (FITQ drafter converter `--out drafter.fitq`): requires opt-in, no fallback.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "drafter.fitq", .data = "" });
        try tmp.dir.writeFile(io, .{ .sub_path = "other.bin", .data = "" });
        var buf: [160]u8 = undefined;
        const fitq_file = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/drafter.fitq", .{tmp.sub_path});
        try t.expectError(error.DFly2QSAFitqOptInRequired, resolveCheckpointKind(io, fitq_file, false));
        try t.expectEqual(CheckpointKind.fitq, try resolveCheckpointKind(io, fitq_file, true));
        const other_file = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/other.bin", .{tmp.sub_path});
        try t.expectError(error.DFly2QSAMissingWeights, resolveCheckpointKind(io, other_file, true));
    }
}
