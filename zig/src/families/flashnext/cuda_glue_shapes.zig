//! flashnext_attn.cu's launch shapes for cuda_glue.zig: the attention chunks' and the indexer scores' dynamic shared
const std = @import("std");

/// The attention tiles' head width and query heads a KV head (flashnext_attn.cu's HD and QR).
pub const tile_head_dim = 256;
pub const tile_heads = 16;

/// fn_attn_chunks' staged rows: the query heads, `buffers` 32-key tiles of keys and values (rows padded by 8), bf16 p.
pub fn chunkSmem(buffers: u32) u32 {
    return (tile_heads + buffers * 2 * 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
}

/// The one-buffer form: a tile's keys, then its values, in the same rows of shared memory.
pub fn oneSmem() u32 {
    return (tile_heads + 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
}

/// flashnext_attn_rows2.cuh's R2_SMEM: oneSmem for each of a block's two query rows.
pub const rows2_rows = 2;
pub fn rows2Smem() u32 {
    return rows2_rows * oneSmem();
}

/// flashnext_attn_pairs.cuh's fn_pairs::smem: `group` query heads and a zero row, two pairs of 32-key kv8 tiles of keys
pub fn pairsSmem(group: usize) u32 {
    return @intCast((group + 1) * (tile_head_dim + 8) * 2 + 2 * 2 * 2 * 32 * (tile_head_dim + tile_head_dim / 32 * 2) + 2 * tile_heads * (32 + 8) * 2 + 512 * 4);
}

/// flashnext_attn_fused8.cuh's compact Row8 dynamic shared memory sizes for G <= 8 kv8 prompt attention.
pub const kv8_row_bytes: u32 = tile_head_dim + tile_head_dim / 32 * 2;
pub fn fused8G8PipeSmem() u32 {
    return 8 * (tile_head_dim + 8) * 2 + 2 * 32 * kv8_row_bytes + 8 * (32 + 8) * 2;
}
pub fn fused8G8Rows2Smem() u32 {
    return tile_heads * (tile_head_dim + 8) * 2 + 2 * 32 * kv8_row_bytes + tile_heads * (32 + 8) * 2;
}

/// The indexer scores' rows a CTA (1, 2, 4, 8) for `rows` rows, as an index into the glue's 1-, 2-, 4- and 8-row forms.
pub fn scoreTile(rows: usize) u2 {
    return if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else 3;
}

/// The 1-, 2- and 4-row scores' staged pooled rows (flashnext_qsa_tile.cuh's qsa_tile::staged_bytes): 256 rows of
pub const scores_staged: u32 = 256 * (128 * 2 + 16);

test "launch shapes: the pairs' bytes leave two CTAs a multiprocessor at 12 heads; rows a scores CTA" {
    // sm_80: 167,936 shared bytes a multiprocessor, 1 KiB reserved a CTA, 1 KiB of static softmax sums a CTA
    try std.testing.expectEqual(@as(u32, 81_104), pairsSmem(12));
    try std.testing.expect(2 * (pairsSmem(12) + 1024 + 1024) <= 167_936);
    for ([_]usize{ 1, 2, 3, 4, 5, 8, 16 }, [_]u2{ 0, 1, 2, 2, 3, 3, 3 }) |rows, tile| try std.testing.expectEqual(tile, scoreTile(rows));
    try std.testing.expectEqual(@as(u32, 53_248), rows2Smem());
}
