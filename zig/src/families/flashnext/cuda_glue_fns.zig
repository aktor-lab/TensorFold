//! Flash-Next CUDA glue kernel function handles and captured-entry bitmask.
const std = @import("std");
const cuda = @import("cuda");

pub const Fns = struct {
    wb0: cuda.Function,
    wb_moe: cuda.Function,
    wb_slices: cuda.Function,
    wb_bf16: cuda.Function,
    // each writeback with fn_hc_normalize in one block a row (2560 columns, 4 streams): the same bits
    wbn0: cuda.Function,
    wbn_moe: cuda.Function,
    wbn_slices: cuda.Function,
    // the same three carrying a FITQ down's producer, and the FITQ read-out's reduce reading its rows in place
    wbn0_feed: cuda.Function,
    wbn_moe_feed: cuda.Function,
    wbn_slices_feed: cuda.Function,
    // prompt rows: each writeback, normalize and (a feed) the down's producer, a block a row on 320 (or 256 for d=2048) threads
    wbn_rows0: cuda.Function,
    wbn_rows_moe: cuda.Function,
    wbn_rows_slices: cuda.Function,
    wbn_rows_bf16: cuda.Function,
    wbn_rows0_d2048: cuda.Function,
    wbn_rows_moe_d2048: cuda.Function,
    wbn_rows_slices_d2048: cuda.Function,
    wbn_rows_bf16_d2048: cuda.Function,
    wbn_rows_moe_bf16_d2048: cuda.Function,
    wbn_rows_moe_bf16_shf32_d2048: cuda.Function,
    wbn_rows0_tail_d2048: cuda.Function,
    wbn_rows_bf16_tail_d2048: cuda.Function,
    wbn_rows_moe_bf16_tail_d2048: cuda.Function,
    wbn_rows_moe_bf16_shf32_tail_d2048: cuda.Function,
    reduce_act_fitq: cuda.Function,
    reduce_act_fitq_r256: cuda.Function,
    rot_down: cuda.Function, // the down's producer alone at feed_down's geometry
    rot_down_spread: cuda.Function, // the same over a row's five Hadamard blocks on five CTAs
    // the FITQ read-out at decode rows in one launch (flashnext_hc_readout.cuh), at a verify pass's rows (_v), and the
    readout_p8: cuda.Function,
    readout_v8: cuda.Function,
    readout_p8_w8192: cuda.Function,
    readout_v8_w8192: cuda.Function,
    w8192_prod2: cuda.Function,
    w8192_dn8_s8: cuda.Function,
    w8192_dn8_s8_mid: cuda.Function,
    w8192_dn8_s32: cuda.Function,
    w8192_up8: cuda.Function,
    inject_fitq: cuda.Function,
    // fast decode exact BF16 read-out (flashnext_hc_bf16.cuh)
    bf16_wbn: cuda.Function,
    bf16_dn8_act: cuda.Function,
    bf16_dn8: cuda.Function,
    bf16_dn16: cuda.Function,
    bf16_up32_mix: cuda.Function,
    bf16_up32: cuda.Function,
    bf16_wbn_q4: cuda.Function,
    bf16_dn8_act_q4: cuda.Function,
    bf16_dn8_q4: cuda.Function,
    bf16_dn16_q4: cuda.Function,
    bf16_up32_mix_q4: cuda.Function,
    bf16_up32_q4: cuda.Function,
    normalize: cuda.Function,
    normalize_cols: cuda.Function, // fn_hc_normalize's bits over 256-column slices (dims a multiple of 256)
    dense_mix8: cuda.Function, // fn_hc_dense_mix's bits, a warp a 32-column group, eight a block
    normalize_rows: cuda.Function, // fn_hc_normalize_cols' bits, a block a row (prompt rows)
    dense_mix_rows: cuda.Function, // fn_hc_dense_mix8's bits, a block a row (prompt rows)
    dense_mix_lut_smem: cuda.Function, // SMEM sigmoid LUT + streaming-store exact dense mix
    dense_mix: cuda.Function,
    shared_swiglu: cuda.Function,
    shared_scatter: cuda.Function,
    down: cuda.Function,
    reduce_act: cuda.Function,
    upmix: cuda.Function,
    upmix_up: cuda.Function,
    rinv: cuda.Function,
    mix_h: cuda.Function,
    ple_gate: cuda.Function,
    ple_conv: cuda.Function,
    ple_conv_tree: cuda.Function,
    add_streams: cuda.Function,
    prep: cuda.Function,
    prep_media: cuda.Function,
    pool_media: cuda.Function,
    gate: cuda.Function,
    pool: cuda.Function,
    scores: cuda.Function,
    scores_tile: [4]cuda.Function, // 1, 2, 4 and 8 rows a CTA: the same sums a (row, block)
    scores_tc: cuda.Function, // BF16 TC 64x64 QSA indexer scores (sm_80+, 32 KiB static SMEM)
    scores_tc_paged: cuda.Function, // BF16 TC 64x64 QSA indexer scores through page table
    chunks: cuda.Function,
    chunks_ahead: cuda.Function,
    chunks_one: cuda.Function,
    fused: cuda.Function,
    fused2: cuda.Function, // fn_attn_fused for two query rows a block, one load of a dense pair's tiles (same bits)
    merge: cuda.Function,
    merge_gate: cuda.Function, // fn_attn_merge then fn_attn_gate in one launch (the same program grid)
    /// The cache entries through a page table (TF_FLASHNEXT_KV_PAGES).
    prep_paged: cuda.Function,
    prep_media_paged: cuda.Function,
    pool_paged: cuda.Function,
    pool_media_paged: cuda.Function,
    scores_paged: cuda.Function,
    chunks_ahead_paged: cuda.Function,
    /// A shared round's lanes in one launch a kernel (flashnext_attn_lanes.cuh, TF_FLASHNEXT_ATTN_LANES).
    prep_lanes: cuda.Function,
    pool_lanes: cuda.Function,
    scores_lanes: [4]cuda.Function,
    chunks_lanes: cuda.Function,
    merge_lanes: cuda.Function,
    merge_gate_lanes: cuda.Function,
    chunks_one_paged: cuda.Function,
    fused_paged: cuda.Function,
    // --kv-cache fp8: the same launches over kv8 rows (flashnext_attn.cu's kv8), whole windows only
    prep8: cuda.Function,
    prep8_media: cuda.Function,
    chunks_pairs8: cuda.Function, // the four-warp kv8 decode chunks' sums on eight warps, two tiles at a time
    chunks_one8: cuda.Function,
    fused8: cuda.Function,
    fused8_g8_pipe: cuda.Function,
    fused8_g8_rows2: cuda.Function,
    prep8_lanes: cuda.Function,
    chunks_pairs8_lanes: cuda.Function,
    prep_tree: cuda.Function,
    prep8_tree: cuda.Function,
    scores_tree_prefix: cuda.Function,
    scores_tree_tail: cuda.Function,
    attn_keep_tree: cuda.Function,
};

/// The captured entry points our glue replaces, by Triton name (TF_FLASHNEXT_OWNED lists them).
pub const entries = [_][]const u8{ "_embed", "_rmsnorm", "_add_streams", "_attn_prep", "_attn_gate", "_chunks", "_merge", "_pool", "_scores", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_router", "_topk_rows" };

/// The bit of entry `name` in Glue.mixed.
pub fn entryBit(comptime name: []const u8) u32 {
    inline for (entries, 0..) |e, i| if (comptime std.mem.eql(u8, e, name)) return 1 << i;
    @compileError("no entry point " ++ name);
}

/// With a captured set loaded, the entries TF_FLASHNEXT_OWNED names ("all", or Triton names) run ours: an A/B switch.
pub fn mixedFromEnv() u32 {
    const v = std.mem.span(std.c.getenv("TF_FLASHNEXT_OWNED") orelse return 0);
    if (std.mem.eql(u8, v, "all")) return (1 << entries.len) - 1;
    var bits: u32 = 0;
    var it = std.mem.tokenizeAny(u8, v, ", ");
    while (it.next()) |name| for (entries, 0..) |e, i| if (std.mem.eql(u8, e, name)) {
        bits |= @as(u32, 1) << @intCast(i);
    };
    return bits;
}

/// fn_hc_dense_mix_lut_smem_opt's blocks a multiprocessor: each stages the sigmoid LUT in SMEM once, then takes rows.
pub const mix_lut_blocks_per_sm: usize = 6;

/// On by default: prompt rows' dense mix takes its sigmoids from a block's table (same bits); TF_FLASHNEXT_HC_MIX_LUT=0
pub fn mixLutOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: prompt rows' fused attention takes two rows a block (fn_attn_fused2, same bits);
pub fn rows2On() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// TF_FLASHNEXT_QSA_TC (default 1): BF16 tensor-core QSA indexer scores (`0` uses scalar bit-exact `qsa_tile::scores`).
pub fn qsaTcOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_QSA_TC", true) catch true;
}

/// TF_FLASHNEXT_GDN_KHEAD (default 1): shared-K-head GDN chunk scan (`0` uses strict bit-exact `v4_2w`).
pub fn gdnKheadOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_KHEAD", true) catch true;
}

/// TF_FLASHNEXT_FUSED8_PIPE (default 1): G <= 8 exact kv8 fused prompt attention (`0` falls back to base `fn_attn_fused8`).
pub fn fused8PipeOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_FUSED8_PIPE", true) catch true;
}

/// TF_FLASHNEXT_FUSED8_DENSE (default 1): G <= 8 exact kv8 2-row packed dense prompt attention (`0` disables dense packing).
pub fn fused8DenseOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_FUSED8_DENSE", true) catch true;
}

pub fn loadFns(hc: *const cuda.Module, attn: *const cuda.Module) !Fns {
    return .{
        .wb0 = try hc.function("fn_hc_writeback0"),
        .wb_moe = try hc.function("fn_hc_writeback_moe"),
        .wb_slices = try hc.function("fn_hc_writeback_slices"),
        .wb_bf16 = try hc.function("fn_hc_writeback_bf16"),
        .wbn0 = try hc.function("fn_hc_writeback_norm0"),
        .wbn_moe = try hc.function("fn_hc_writeback_norm_moe"),
        .wbn_slices = try hc.function("fn_hc_writeback_norm_slices"),
        .wbn0_feed = try hc.function("fn_hc_writeback_norm0_feed"),
        .wbn_moe_feed = try hc.function("fn_hc_writeback_norm_moe_feed"),
        .wbn_slices_feed = try hc.function("fn_hc_writeback_norm_slices_feed"),
        .wbn_rows0 = try hc.function("fn_hc_wbn_rows0"),
        .wbn_rows_moe = try hc.function("fn_hc_wbn_rows_moe"),
        .wbn_rows_slices = try hc.function("fn_hc_wbn_rows_slices"),
        .wbn_rows_bf16 = try hc.function("fn_hc_wbn_rows_bf16"),
        .wbn_rows0_d2048 = try hc.function("fn_hc_wbn_rows0_d2048"),
        .wbn_rows_moe_d2048 = try hc.function("fn_hc_wbn_rows_moe_d2048"),
        .wbn_rows_slices_d2048 = try hc.function("fn_hc_wbn_rows_slices_d2048"),
        .wbn_rows_bf16_d2048 = try hc.function("fn_hc_wbn_rows_bf16_d2048"),
        .wbn_rows_moe_bf16_d2048 = try hc.function("fn_hc_wbn_rows_moe_bf16_d2048"),
        .wbn_rows_moe_bf16_shf32_d2048 = try hc.function("fn_hc_wbn_rows_moe_bf16_shf32_d2048"),
        .wbn_rows0_tail_d2048 = try hc.function("fn_hc_wbn_rows0_tail_d2048"),
        .wbn_rows_bf16_tail_d2048 = try hc.function("fn_hc_wbn_rows_bf16_tail_d2048"),
        .wbn_rows_moe_bf16_tail_d2048 = try hc.function("fn_hc_wbn_rows_moe_bf16_tail_d2048"),
        .wbn_rows_moe_bf16_shf32_tail_d2048 = try hc.function("fn_hc_wbn_rows_moe_bf16_shf32_tail_d2048"),
        .reduce_act_fitq = try hc.function("fn_hc_reduce_act_fitq"),
        .reduce_act_fitq_r256 = try hc.function("fn_hc_reduce_act_fitq_r256"),
        .rot_down = try hc.function("fn_hc_rot_down"),
        .rot_down_spread = try hc.function("fn_hc_rot_down_spread"),
        .readout_p8 = try hc.function("fn_hc_readout_plain8"),
        .readout_v8 = try hc.function("fn_hc_readout_v_plain8"),
        .readout_p8_w8192 = try hc.function("fn_hc_readout_plain8_w8192"),
        .readout_v8_w8192 = try hc.function("fn_hc_readout_v_plain8_w8192"),
        .w8192_prod2 = try hc.function("fn_hc_w8192_prod2"),
        .w8192_dn8_s8 = try hc.function("fn_hc_w8192_dn8_s8"),
        .w8192_dn8_s8_mid = try hc.function("fn_hc_w8192_dn8_s8_mid"),
        .w8192_dn8_s32 = try hc.function("fn_hc_w8192_dn8_s32"),
        .w8192_up8 = try hc.function("fn_hc_w8192_up8"),
        .inject_fitq = try hc.function("fn_hc_inject_fitq"),
        .bf16_wbn = try hc.function("fn_hc_bf16_wbn"),
        .bf16_dn8_act = try hc.function("fn_hc_bf16_dn8_act"),
        .bf16_dn8 = try hc.function("fn_hc_bf16_dn8"),
        .bf16_dn16 = try hc.function("fn_hc_bf16_dn16"),
        .bf16_up32_mix = try hc.function("fn_hc_bf16_up32_mix"),
        .bf16_up32 = try hc.function("fn_hc_bf16_up32"),
        .bf16_wbn_q4 = try hc.function("fn_hc_bf16_wbn_q4"),
        .bf16_dn8_act_q4 = try hc.function("fn_hc_bf16_dn8_act_q4"),
        .bf16_dn8_q4 = try hc.function("fn_hc_bf16_dn8_q4"),
        .bf16_dn16_q4 = try hc.function("fn_hc_bf16_dn16_q4"),
        .bf16_up32_mix_q4 = try hc.function("fn_hc_bf16_up32_mix_q4"),
        .bf16_up32_q4 = try hc.function("fn_hc_bf16_up32_q4"),
        .normalize = try hc.function("fn_hc_normalize"),
        .normalize_cols = try hc.function("fn_hc_normalize_cols"),
        .dense_mix8 = try hc.function("fn_hc_dense_mix8"),
        .normalize_rows = try hc.function("fn_hc_normalize_rows"),
        .dense_mix_rows = try hc.function("fn_hc_dense_mix_rows"),
        .dense_mix_lut_smem = try hc.function("fn_hc_dense_mix_lut_smem_opt"),
        .dense_mix = try hc.function("fn_hc_dense_mix"),
        .shared_swiglu = try hc.function("fn_shared_swiglu"),
        .shared_scatter = try hc.function("fn_shared_scatter"),
        .down = try hc.function("fn_hc_down"),
        .reduce_act = try hc.function("fn_hc_reduce_act"),
        .upmix = try hc.function("fn_hc_upmix"),
        .upmix_up = try hc.function("fn_hc_upmix_up"),
        .rinv = try hc.function("fn_hc_rinv"),
        .mix_h = try hc.function("fn_hc_mix_h"),
        .ple_gate = try hc.function("fn_ple_gate"),
        .ple_conv = try hc.function("fn_ple_conv"),
        .ple_conv_tree = try hc.function("fn_ple_conv_tree"),
        .add_streams = try hc.function("fn_add_streams"),
        .prep = try attn.function("fn_attn_prep"),
        .prep_media = try attn.function("fn_attn_prep_media"),
        .pool_media = try attn.function("fn_qsa_pool_media"),
        .gate = try attn.function("fn_attn_gate"),
        .pool = try attn.function("fn_qsa_pool"),
        .scores = try attn.function("fn_qsa_scores"),
        .scores_tile = .{ try attn.function("fn_qsa_scores_r1"), try attn.function("fn_qsa_scores_r2"), try attn.function("fn_qsa_scores_r4"), try attn.function("_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii") },
        .scores_tc = try attn.function("fn_qsa_scores_tc"),
        .scores_tc_paged = try attn.function("fn_qsa_scores_tc_paged"),
        .chunks = try attn.function("fn_attn_chunks"),
        .chunks_ahead = try attn.function("fn_attn_chunks_ahead"),
        .chunks_one = try attn.function("fn_attn_chunks_one"),
        .fused = try attn.function("fn_attn_fused"),
        .fused2 = try attn.function("fn_attn_fused2"),
        .merge = try attn.function("fn_attn_merge"),
        .merge_gate = try attn.function("fn_attn_merge_gate"),
        .prep_paged = try attn.function("fn_attn_prep_paged"),
        .prep_media_paged = try attn.function("fn_attn_prep_media_paged"),
        .pool_paged = try attn.function("fn_qsa_pool_paged"),
        .pool_media_paged = try attn.function("fn_qsa_pool_media_paged"),
        .scores_paged = try attn.function("fn_qsa_scores_paged"),
        .chunks_ahead_paged = try attn.function("fn_attn_chunks_ahead_paged"),
        .prep_lanes = try attn.function("fn_attn_prep_lanes"),
        .pool_lanes = try attn.function("fn_qsa_pool_lanes"),
        .scores_lanes = .{ try attn.function("fn_qsa_scores_lanes1"), try attn.function("fn_qsa_scores_lanes2"), try attn.function("fn_qsa_scores_lanes4"), try attn.function("fn_qsa_scores_lanes") },
        .chunks_lanes = try attn.function("fn_attn_chunks_lanes"),
        .merge_lanes = try attn.function("fn_attn_merge_lanes"),
        .merge_gate_lanes = try attn.function("fn_attn_merge_gate_lanes"),
        .chunks_one_paged = try attn.function("fn_attn_chunks_one_paged"),
        .fused_paged = try attn.function("fn_attn_fused_paged"),
        .prep8 = try attn.function("fn_attn_prep8"),
        .prep8_media = try attn.function("fn_attn_prep8_media"),
        .chunks_pairs8 = try attn.function("fn_attn_chunks_pairs8"),
        .chunks_one8 = try attn.function("fn_attn_chunks_one8"),
        .fused8 = try attn.function("fn_attn_fused8"),
        .fused8_g8_pipe = try attn.function("fn_attn_fused8_g8_pipe"),
        .fused8_g8_rows2 = try attn.function("fn_attn_fused8_g8_rows2"),
        .prep8_lanes = try attn.function("fn_attn_prep8_lanes"),
        .chunks_pairs8_lanes = try attn.function("fn_attn_chunks_pairs8_lanes"),
        .prep_tree = try attn.function("fn_attn_prep_tree"),
        .prep8_tree = try attn.function("fn_attn_prep8_tree"),
        .scores_tree_prefix = try attn.function("fn_qsa_scores_tree_prefix"),
        .scores_tree_tail = try attn.function("fn_qsa_scores_tree_tail"),
        .attn_keep_tree = try attn.function("fn_attn_keep_tree"),
    };
}
