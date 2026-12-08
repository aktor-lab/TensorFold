//! One stream's device bytes at a rank's heads: DeltaNet conv windows and states, attention caches, the n-gram tail.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const pages = @import("cuda_pages.zig");
const Heads = @import("cuda_heads.zig").Heads;

const linear_n = wt.linear_n;
const attn_n = wt.attn_n;
const index_dim = wt.index_dim;
const max_tokens = wt.window;

/// One DeltaNet layer's conv window: the last taps - 1 rows of the heads' conv channels, bf16.
pub fn convBytes(h: Heads) usize {
    return (gdn.taps - 1) * h.convDim() * 2;
}

/// Opt-in GDN recurrent state storage format (TF_FLASHNEXT_GDN_STATE_DTYPE; default fp32, bit-exact).
pub const GdnStateDtype = enum(u8) {
    fp32 = 0,
    fp16_scaled = 1,
    fp8_scaled = 2,
};

/// Active base GDN recurrent state storage format from TF_FLASHNEXT_GDN_STATE_DTYPE.
pub fn gdnStateDtype() GdnStateDtype {
    const word = @import("sys").environment.read(u8, "TF_FLASHNEXT_GDN_STATE_DTYPE", 0) catch 0;
    return switch (word) {
        1 => .fp16_scaled,
        2 => .fp8_scaled,
        else => .fp32,
    };
}

/// Bitmask of GDN linear layer indices kept in exact fp32 when base dtype != fp32.
pub fn gdnStateFp32Mask() u64 {
    if (gdnStateDtype() == .fp32) return 0;
    return @import("sys").environment.read(u64, "TF_FLASHNEXT_GDN_STATE_FP32_MASK", 0) catch 0;
}

/// Effective GDN recurrent state storage format for linear layer `li`.
pub fn gdnStateDtypeLayer(li: usize) GdnStateDtype {
    const base = gdnStateDtype();
    if (base == .fp32) return .fp32;
    if (li < 64 and ((gdnStateFp32Mask() >> @intCast(li)) & 1) != 0) return .fp32;
    return base;
}

/// TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled: opt-in per-head-row E8M0-scaled FP16 GDN recurrent state (default: fp32).
pub fn gdnStateFp16Scaled() bool {
    return gdnStateDtype() == .fp16_scaled;
}

/// One DeltaNet layer's per-head-row E8M0-scaled FP16 recurrent state: [nv, dv, dk] fp16 + [nv, dv] u8 scales.
pub fn stateBytesFp16s(h: Heads) usize {
    return h.nv * gdn.dv * (gdn.dk * 2 + 1);
}

/// One DeltaNet layer's per-32 FP32-scaled FP8-E4M3 recurrent state: [nv, dv, dk] u8 + [nv, dv, dk/32] f32 scales.
pub fn stateBytesFp8s(h: Heads) usize {
    return h.nv * gdn.dv * (gdn.dk + (gdn.dk / 32) * 4);
}

/// One DeltaNet layer's recurrent state bytes for a given storage format.
pub fn stateBytesFor(h: Heads, dtype: GdnStateDtype) usize {
    return switch (dtype) {
        .fp32 => h.nv * gdn.dk * gdn.dv * 4,
        .fp16_scaled => stateBytesFp16s(h),
        .fp8_scaled => stateBytesFp8s(h),
    };
}

/// One DeltaNet layer's recurrent state bytes for linear layer `li` (honoring TF_FLASHNEXT_GDN_STATE_FP32_MASK).
pub fn stateBytesLayer(h: Heads, li: usize) usize {
    return stateBytesFor(h, gdnStateDtypeLayer(li));
}

/// Total DeltaNet recurrent state bytes across all linear layers for heads `h`.
pub fn totalStateBytes(h: Heads) usize {
    var total: usize = 0;
    for (0..h.linearLayers()) |li| total += stateBytesLayer(h, li);
    return total;
}

/// Total DeltaNet recurrent state bytes with each layer aligned up to `alignment`.
pub fn totalStateBytesAligned(h: Heads, alignment: usize) usize {
    var total: usize = 0;
    for (0..h.linearLayers()) |li| total += std.mem.alignForward(usize, stateBytesLayer(h, li), alignment);
    return total;
}

/// Byte offset of linear layer `li`'s state within the packed state section of a snapshot.
pub fn stateOffsetLayer(h: Heads, li: usize) usize {
    var off: usize = 0;
    for (0..li) |i| off += stateBytesLayer(h, i);
    return off;
}

/// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix by default, or scaled fp16/fp8 when opted in.
pub fn stateBytes(h: Heads) usize {
    return stateBytesFor(h, gdnStateDtype());
}

/// One attention layer's keys (or values) for `cap` positions of the heads' KV heads.
pub fn kvBytes(cap: usize, h: Heads) usize {
    return cap * h.kvRow();
}

/// One attention layer's indexer keys for `cap` positions: whole on every rank.
pub fn indexBytes(cap: usize) usize {
    return cap * index_dim * 2;
}

/// One attention layer's pooled indexer keys for a cache of `cap` tokens: a bf16 row of 128 a block of 4.
pub fn pooledBytes(cap: usize) usize {
    return (cap + wt.index_ratio - 1) / wt.index_ratio * index_dim * 2;
}

/// Every attention layer's contiguous caches for `cap` positions: keys, values, indexer keys and pooled blocks.
fn attnBytes(cap: usize, h: Heads) usize {
    return h.fullLayers() * (2 * kvBytes(cap, h) + indexBytes(cap) + pooledBytes(cap));
}

/// Device bytes `Engine.newSeq(cap)` allocates: conv tails, recurrent states, KV with indexer keys, the n-gram tail.
pub fn seqBytes(cap: usize, h: Heads) usize {
    const linear = h.linearLayers() * convBytes(h) + totalStateBytes(h);
    return linear + attnBytes(cap, h) + wt.ple_tail_n * h.wide() * 2;
}

/// Contiguous storage or the page diagnostic's rounded arena and table, with every live allocation priced.
pub fn seqBytesPaged(cap: usize, tokens: usize, h: Heads) !usize {
    if (cap == 0 or cap > max_tokens) return error.BadFlashNextPageTest;
    if (tokens == 0) return seqBytes(cap, h);
    // the pages hold the whole layer's KV rows (cuda_pages.zig): a rank's half heads take none
    if (!h.eql(.full)) return error.FlashNextPagesUnsupported;
    const p = try pages.checkedLayout(cap, tokens);
    return std.math.add(usize, seqBytes(cap, h) - attnBytes(cap, h), p.total) catch error.BadFlashNextPageTest;
}

test "a sequence's device bytes grow by the twelve attention layers' keys, values, indexer keys and pooled blocks" {
    for ([_]Heads{ .full, .half }) |h| {
        const per_token = attn_n * (2 * h.kv * wt.head_dim * 2 + index_dim * 2);
        try std.testing.expectEqual(per_token, seqBytes(6, h) - seqBytes(5, h));
        try std.testing.expectEqual(per_token + attn_n * index_dim * 2, seqBytes(5, h) - seqBytes(4, h));
        try std.testing.expect(seqBytes(max_tokens, h) > max_tokens * per_token);
    }
}

test "a stream at 65,536 tokens: 1.84 GiB with the whole layer, 1.04 GiB with a rank's half of the heads" {
    const cap = 65536;
    // 36 DeltaNet layers: 3 conv rows of 10,240 or 5,120 bf16 channels, 48 or 24 fp32 states of 128 x 128
    const full_linear: usize = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
    const half_linear: usize = 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4);
    // 12 attention layers: 2 or 1 KV heads of 256 bf16 keys and values, 128 indexer keys, a pooled row a block of 4
    const full_attn: usize = 12 * (cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
    const half_attn: usize = 12 * (cap * (2 * 1 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
    const tail: usize = 9 * 4 * 2560 * 2;
    try std.testing.expectEqual(full_linear + full_attn + tail, seqBytes(cap, .full));
    try std.testing.expectEqual(half_linear + half_attn + tail, seqBytes(cap, .half));
    try std.testing.expectEqual(@as(usize, 1_977_913_344), seqBytes(cap, .full));
    try std.testing.expectEqual(@as(usize, 1_114_877_952), seqBytes(cap, .half));
    try std.testing.expectEqual(@as(usize, 30720), convBytes(.half));
    try std.testing.expectEqual(@as(usize, 1_572_864), stateBytes(.half));
    try std.testing.expectEqual(@as(usize, 1_052_672), stateBytesFp16s(.qwen4_moe));
    try std.testing.expectEqual(@as(usize, 589_824), stateBytesFp8s(.qwen4_moe));
    try std.testing.expectEqual(@as(usize, cap * 512), kvBytes(cap, .half));
}

test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads" {
    try std.testing.expectEqual(seqBytes(64, .half), try seqBytesPaged(64, 0, .half));
    try std.testing.expectError(error.FlashNextPagesUnsupported, seqBytesPaged(64, 16, .half));
    try std.testing.expect(try seqBytesPaged(64, 16, .full) > 0);
    try std.testing.expectError(error.BadFlashNextPageTest, seqBytesPaged(0, 0, .half));
}
