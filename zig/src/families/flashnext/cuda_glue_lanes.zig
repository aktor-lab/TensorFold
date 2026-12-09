//! cuda_glue.zig's launches of a shared round's lanes in one launch a kernel (flashnext_attn_lanes.cuh and the
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const shapes = @import("cuda_glue_shapes.zig");
const Glue = @import("cuda_glue.zig").Glue;
const Heads = @import("cuda_heads.zig").Heads;

const go = Glue.go;
const ptrs = Glue.ptrs;
const ints = Glue.ints;
const cdiv = @import("cuda_glue.zig").cdiv;

/// attnPrep over the round's `rows` rows (the layer's heads `h`), each into its lane's caches at its lane's positions.
pub fn attnPrepLanes(g: *const Glue, s: cuda.Stream, proj: u64, lp: u64, li: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, iq: u64, eps: f32, rows: usize, h: Heads) !void {
    if (wt.head_dim != shapes.tile_head_dim) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ proj, lp, li, q_scale, k_scale, i_scale, inv, q, iq });
    a.add(eps);
    ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
    try go(if (g.kv8) g.f.prep8_lanes else g.f.prep_lanes, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, shapes.tile_head_dim, 0, &a);
}

/// qsaPool for `lanes` lanes of up to `max_rows` rows each.
pub fn qsaPoolLanes(g: *const Glue, s: cuda.Stream, lp: u64, li: u64, k_scale: u64, inv: u64, eps: f32, lanes: usize, max_rows: usize) !void {
    var a: cuda.Args = .{};
    ptrs(&a, &.{ lp, li, k_scale, inv });
    a.add(eps);
    ints(&a, &.{ wt.index_dim, wt.half, wt.index_ratio });
    try go(g.f.pool_lanes, s, .{ max_rows / wt.index_ratio + 2, lanes, 1 }, wt.index_dim, 0, &a);
}

/// qsaScores (four indexer heads) for `lanes` lanes, each lane's rows at its first row of sc, rows nb apart.
pub fn qsaScoresLanes(g: *const Glue, s: cuda.Stream, iq: u64, lp: u64, li: u64, sc: u64, nb: usize, lanes: usize, max_rows: usize, max_blocks: usize) !void {
    if (wt.index_dim != 128 or wt.index_heads != 4) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ iq, lp, li, sc });
    ints(&a, &.{ nb, wt.index_ratio, wt.index_top });
    const t = shapes.scoreTile(max_rows);
    try go(g.f.scores_lanes[t], s, .{ cdiv(max_rows, @as(usize, 1) << t), cdiv(max_blocks, 256), lanes }, 256, if (t < 3) shapes.scores_staged else 0, &a);
}

/// attnChunks (sparse, the next tile ahead) over the round's rows, up to `chunks` chunks a row.
pub fn attnChunksLanes(g: *const Glue, s: cuda.Stream, q: u64, lp: u64, li: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize) !void {
    const kv: usize = h.kv;
    const group = h.q / kv;
    if (group > shapes.tile_heads) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ q, lp, li, po, pm, pl, ids, nk, sparse });
    ints(&a, &.{ h.q, kv, group, 512, wt.nch });
    a.add(@as(f32, 0.0625));
    ints(&a, &.{ wt.index_idw, 1 });
    try go(if (g.kv8) g.f.chunks_pairs8_lanes else g.f.chunks_lanes, s, .{ rows, kv, chunks }, if (g.kv8) 256 else 128, if (g.kv8) shapes.pairsSmem(group) else shapes.chunkSmem(2), &a);
}

/// attnMerge (sparse) over the round's rows.
pub fn attnMergeLanes(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, li: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads) !void {
    var a: cuda.Args = .{};
    ptrs(&a, &.{ po, pm, pl, li, out, nk, sparse });
    ints(&a, &.{ h.q, h.kv, h.q / h.kv, 512, wt.nch, 1 });
    try go(g.f.merge_lanes, s, .{ rows, h.q, 1 }, shapes.tile_head_dim, 0, &a);
}

/// attnMergeLanes, then attnGate's rows from it in the same launch (Glue.attnMergeGate's form).
pub fn attnMergeGateLanes(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, li: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, proj: u64, gated: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    ptrs(&a, &.{ po, pm, pl, li, out, nk, sparse });
    ints(&a, &.{ h.q, h.kv, h.q / h.kv, 512, wt.nch, 1 });
    ptrs(&a, &.{ proj, gated, xs });
    ints(&a, &.{h.projN()});
    try go(g.f.merge_gate_lanes, s, .{ rows, h.q, 1 }, shapes.tile_head_dim, 0, &a);
}

/// Glue.load's shared-memory opt-ins for the attention launches that need more than the default.
pub fn allowShared(f: anytype) !void {
    try f.chunks.allowDynamicShared(shapes.chunkSmem(1));
    try f.chunks_ahead.allowDynamicShared(shapes.chunkSmem(2));
    try f.chunks_one.allowDynamicShared(shapes.oneSmem());
    try f.fused.allowDynamicShared(shapes.chunkSmem(1));
    try f.fused2.allowDynamicShared(shapes.rows2Smem());
    try f.chunks_ahead_paged.allowDynamicShared(shapes.chunkSmem(2));
    try f.chunks_lanes.allowDynamicShared(shapes.chunkSmem(2));
    try f.chunks_one_paged.allowDynamicShared(shapes.oneSmem());
    try f.fused_paged.allowDynamicShared(shapes.oneSmem());
    try f.chunks_pairs8.allowDynamicShared(shapes.pairsSmem(shapes.tile_heads));
    try f.chunks_one8.allowDynamicShared(shapes.oneSmem());
    try f.fused8.allowDynamicShared(shapes.oneSmem());
    try f.fused8_g8_pipe.allowDynamicShared(shapes.fused8G8PipeSmem());
    try f.fused8_g8_rows2.allowDynamicShared(shapes.fused8G8Rows2Smem());
    try f.chunks_pairs8_lanes.allowDynamicShared(shapes.pairsSmem(shapes.tile_heads));
    for (f.scores_tile[0..3], f.scores_lanes[0..3]) |one, lanes| {
        try one.allowDynamicShared(shapes.scores_staged);
        try lanes.allowDynamicShared(shapes.scores_staged);
    }
}
