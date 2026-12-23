//! DeltaNet chain-TPR and chunked-prefill launch configs and scratch layout for a Flash Next batched pass.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// fn_gdn_chain_tpr's block: a contiguous range of a layer's (or a rank's) nv x dv state rows (its last argument), four
pub const chain_tpr_max_rows: u32 = 128;
pub const chain_tpr_smem: u32 = 2 * 16 * ((4 * 128 + chain_tpr_max_rows) * 4 + 16);

/// The rows of fn_gdn_chain_tpr's range over `nv` value heads on `sms` SMs: one range an SM (a multiple of 4 rows,
pub fn chainTprRows(nv: u32, sms: u32) u32 {
    const per = (nv * @as(u32, gdn.dv) + sms - 1) / sms;
    return @min(chain_tpr_max_rows, @max(4, (per + 3) / 4 * 4));
}

/// fn_gdn_chain_tpr's launch over `nv` value heads in ranges of `rows` (chainTprRows) state rows.
pub fn chainTpr(nv: u32, rows: u32) cuda.launch.Config {
    return .{ .grid = .{ .x = (nv * @as(u32, gdn.dv) + rows - 1) / rows }, .block = .{ .x = (4 * rows + 31) / 32 * 32 }, .shared = chain_tpr_smem };
}

/// Whether a prompt pass of `rows` rows over heads h takes fn_gdn_chain_tpr_short (16-byte state stores, the same bits)
pub const chain_tpr_short_below: usize = 1536;
pub fn chainTprShort(h: anytype, rows: usize) bool {
    return rows < chain_tpr_short_below or !h.eql(.full);
}

/// 48-SM key-head-aligned fn_gdn_chain_tpr_short_kh48 for Qwen4-35B-A3B (NK=16, NV=32; 48 CTAs, 352 threads, 89,088 B).
pub const chain_tpr_kh48_smem: u32 = 2 * 32 * (2 * 128 * 4 + 88 * 4 + 16);
pub fn chainTprKh48(h: anytype, sms: u32) bool {
    return sms == 48 and h.eql(.qwen4_moe);
}
pub fn chainTprKh48Config() cuda.launch.Config {
    return .{ .grid = .{ .x = 48 }, .block = .{ .x = 352 }, .shared = chain_tpr_kh48_smem };
}

/// Qwen4-35B-A3B (NK=16, NV=32) BF16-intermediate exact (KL=0) GDN prefill chain configs (sm_121 48 SM, sm_120 >=64).
pub const chain_tpr_kh48_bf16_smem: u32 = 2 * 32 * (2 * 128 * 4 + 88 * 2 + 16) + 2 * 32 * 88 * 2;
pub const chain_tpr_kh_bf16_smem: u32 = 2 * 32 * (2 * 128 * 4 + 64 * 2 + 16) + 2 * 32 * 64 * 2;
pub fn chainTprKhBf16(h: anytype, sms: u32) bool {
    return h.eql(.qwen4_moe) and (sms == 48 or sms >= 64);
}
pub fn chainTprKh48Bf16Config() cuda.launch.Config {
    return .{ .grid = .{ .x = 48 }, .block = .{ .x = 352 }, .shared = chain_tpr_kh48_bf16_smem };
}
pub fn chainTprKhBf16Cpk(sms: u32) u32 {
    return @min(@as(u32, 32), @max(@as(u32, 4), sms / 16));
}
pub fn chainTprKhBf16Config(sms: u32) cuda.launch.Config {
    const cpk = chainTprKhBf16Cpk(sms);
    const max_u = (32 + cpk - 1) / cpk;
    const max_rows = max_u * 8;
    return .{ .grid = .{ .x = 16 * cpk }, .block = .{ .x = max_rows * 4 }, .shared = chain_tpr_kh_bf16_smem };
}

/// On by default (DECISIONS 26 Nov, 423-item quality gate + 164/164 MODE=self): a prompt pass of 64 rows or more
pub fn chunkOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_CHUNK", true) catch true;
}

/// TF_FLASHNEXT_GDN_CHUNK_PLANT=1: fn_gdn_chain_chunk rounds the carried state to bf16 after every chunk (the gate's pl
pub fn chunkPlant() bool {
    return false;
}

/// fn_gdn_chain_chunk's shared memory (gdn_chunk::SMEM) and block: 8 warps full (48 CTAs), 4 warps x 2 splits on _h8.
pub const chain_chunk_smem: u32 = 100096;
pub const chain_chunk_h8_smem: u32 = 91904;
pub const chain_chunk_threads: u32 = 256;

/// 2-stage GDN chunk kernel dynamic SMEM sizes and workspace layout (8 key heads, 24 value heads).
pub const gdn_b3_gram_smem: u32 = 58624;
pub const gdn_b3_v4_smem: u32 = 67840;
pub const gdn_b3_kh_smem: u32 = 92928;
pub const GdnChunkScratch = extern struct {
    kh: u64,
    kl: u64,
    qh: u64,
    ql: u64,
    mh: u64,
    ml: u64,
    th: u64,
    tl: u64,
    vec: u64,
};
pub fn gdnChunkScratchBytes(rows: usize) usize {
    const nch_ = cdiv(rows, 32);
    const kq = nch_ * 8 * 32 * gdn.dk * 2;
    const mt = nch_ * 24 * 32 * 32 * 2;
    const vec = nch_ * 24 * 3 * 32 * 4;
    return 4 * kq + 4 * mt + vec;
}
pub fn makeGdnChunkScratch(base: u64, rows: usize) GdnChunkScratch {
    const nch_ = cdiv(rows, 32);
    const kq: u64 = @intCast(nch_ * 8 * 32 * gdn.dk * 2);
    const mt: u64 = @intCast(nch_ * 24 * 32 * 32 * 2);
    return .{
        .kh = base,
        .kl = base + kq,
        .qh = base + 2 * kq,
        .ql = base + 3 * kq,
        .mh = base + 4 * kq,
        .ml = base + 4 * kq + mt,
        .th = base + 4 * kq + 2 * mt,
        .tl = base + 4 * kq + 3 * mt,
        .vec = base + 4 * kq + 4 * mt,
    };
}

/// Whether a prompt pass's chain of `rows` rows over heads `h` (the whole layer's, or a rank's half: nv 24) takes
pub fn chainChunk(h: anytype, rows: usize) bool {
    if (@import("cuda_seq_bytes.zig").gdnStateDtype() != .fp32) return false;
    return rows >= 64 and (h.eql(.full) or h.eql(.half)) and chunkOn();
}
