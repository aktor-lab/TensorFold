//! DFly2-QSA opt-in BF16 runtime driver for Qwen4-35B-A3B (`qwen4_moe`).
//! Zero persistent drafter KV cache: reads target upper-five QSA KV (`23/27/31/35/39`, `ai = 5..9`)
//! strictly read-only at committed top-2051 indices + ephemeral intra-block `(k_loc, v_loc)`.
//! Bidirectional 5-layer trunk + causal HiddenStatesCorrectionQSA (B8 -> 7 proposals) + optional
//! disabled-by-default D0c confidence clipping (`TF_DFLY2_CONF_CLIP`).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const prompt = @import("cuda_prompt.zig");
const mm = @import("dflash_mm.zig");
const cfg_mod = @import("dfly2_qsa_config.zig");
const cap_mod = @import("dfly2_qsa_capture.zig");
const load_mod = @import("dfly2_qsa_load.zig");
const fitq_mod = @import("dfly2_qsa_fitq.zig");
const hc_fusion = @import("dfly2_qsa_hc_fusion.zig");

pub const Config = cfg_mod.Config;
pub const Slot = cap_mod.Slot;
pub const CaptureHook = cap_mod.CaptureHook;
pub const AcceptStats = cap_mod.AcceptStats;
pub const BLOCK = cap_mod.block_size; // 8
pub const NUM_PROPOSALS = cap_mod.num_proposals; // 7
pub const MAX_BS: usize = 16;
pub const VERIFY_CAP: usize = MAX_BS * BLOCK; // 128

const H: usize = 2048;
const NQ: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const HALF: usize = 32;
const INTER: usize = 6144;
const HC_INTER: usize = 2048;
pub const VOCAB: usize = wt.vocab; // 248320
const SCALE: f32 = 1.0 / 16.0; // 1 / sqrt(256)
/// Capacity of opt-in split-K partial scratch in `(b, sq, split)` slots (`2048 * 16 * 256 * 4 B = 32 MiB`).
pub const SPLIT_MAX_SLOTS: usize = 2048;
const SPLIT_PO_BYTES: usize = SPLIT_MAX_SLOTS * NQ * HD * @sizeOf(f32);
const SPLIT_PM_BYTES: usize = SPLIT_MAX_SLOTS * NQ * @sizeOf(f32);
const SPLIT_PL_BYTES: usize = SPLIT_MAX_SLOTS * NQ * @sizeOf(f32);
pub const SPLIT_TOTAL_BYTES: usize = SPLIT_PO_BYTES + SPLIT_PM_BYTES + SPLIT_PL_BYTES;

/// Host-known split-K partition count (CUDA-graph-safe, independent of device `n_ctx`).
/// Guarantees `B * s_q * splitCountFor(B, s_q) <= SPLIT_MAX_SLOTS` for all `B in 1..=16, s_q in 1..=8`.
pub fn splitCountFor(B: usize, s_q: usize) usize {
    return splitCountForSms(B, s_q, 0, false);
}

pub fn s1AsyncDefaultForSms(sms: u32, gqa_mma: bool) bool {
    _ = sms;
    return !gqa_mma;
}

pub fn hcForkDefaultForSms(sms: u32) bool {
    return sms == 0 or sms > 96;
}

pub fn splitCountForSms(B: usize, s_q: usize, sms: u32, use_mma: bool) usize {
    const b = @max(@as(usize, 1), B);
    const max_fit = @max(1, SPLIT_MAX_SLOTS / @max(1, b * s_q));
    if (use_mma and s_q == BLOCK) {
        // MMA Q_ROWS=8 kernel (128 threads, 2 CTAs/SM): B*2*n_splits CTAs.
        if (sms > 0 and sms <= 64) {
            // GB10 (48 SMs):
            if (b == 1) return @min(24, max_fit);
            if (b <= 4) return @min(12, max_fit);
            if (b <= 8) return @min(6, max_fit);
            return @min(3, max_fit);
        }
        if (sms > 64 and sms < 144) {
            // Mid-SM Blackwell (e.g. 80-SM PRO 4500): wave-aligned 2 CTAs/SM (0 tail wave).
            const sm: usize = @intCast(sms);
            const target_ctas = if (b == 1) @min(2 * sm, 128) else 2 * sm;
            return @max(1, @min(target_ctas / (2 * b), max_fit));
        }
        // PRO 6000 188-SM wave-aligned splits (avoids 4-CTA tail waves past 188/376):
        if (b == 1) return @min(48, max_fit);
        if (b <= 4) return @min(23, max_fit);
        if (b <= 8) return @min(11, max_fit);
        return @min(11, max_fit);
    }
    if (use_mma and s_q == 1) {
        // s_q=1 causal HC kernel (s1_mma 3 CTAs/SM on GB10/PRO6000; s1_async 4 CTAs/SM on 80-SM PRO4500): B*2*n_splits CTAs.
        if (sms > 0 and sms <= 64) {
            // GB10 (48 SMs):
            if (b == 1) return @min(48, max_fit);
            if (b <= 4) return @min(24, max_fit);
            if (b <= 8) return @min(12, max_fit);
            return @min(3, max_fit);
        }
        if (sms > 64 and sms < 144) {
            // Mid-SM Blackwell (e.g. 80-SM PRO 4500): wave-aligned 4 CTAs/SM for cp.async s1.
            const sm: usize = @intCast(sms);
            const target_ctas = if (b == 1) @min(2 * sm, 128) else 4 * sm;
            return @max(1, @min(target_ctas / (2 * b), max_fit));
        }
        // PRO 6000 188-SM wave-aligned splits (188/376/368/736 CTAs):
        if (b == 1) return @min(94, max_fit);
        if (b <= 4) return @min(47, max_fit);
        if (b <= 8) return @min(23, max_fit);
        return @min(23, max_fit);
    }
    if (s_q >= 4 and (s_q & 3) == 0) {
        if (b == 1 and s_q == 8) return @min(48, max_fit);
        if (b <= 4 and s_q == 8) return @min(24, max_fit);
        if (b <= 8 and s_q == 8) return @min(11, max_fit);
        return @min(5, max_fit);
    }
    const bs = @max(1, b * s_q);
    if (bs == 1) return 64;
    if (bs <= 4) return 48;
    if (bs <= 8) return 32;
    return @max(1, @min(32, SPLIT_MAX_SLOTS / bs));
}

const DraftMeta = extern struct {
    ids: [MAX_BS]u32,
    pos: [MAX_BS]i32,
    prev_h_ptrs: [MAX_BS]u64,
    kv_ptrs: [5][2 * MAX_BS]u64,
    idx_ptrs: [5][MAX_BS]u64,
    cnt_ptrs: [5][MAX_BS]u64,
    cum_clip: f32,
    max_k: u32,
    surv_alpha: f32,
    _pad: u32,
    extra_cnt: [MAX_BS]u32,
    extra_rows: [MAX_BS][cap_mod.max_extra_high_ids]u32,
};

const DraftOut = extern struct {
    tok: [NUM_PROPOSALS * MAX_BS]u32,
    conf: [NUM_PROPOSALS * MAX_BS]f32,
};

pub const CommitJob = extern struct {
    slot_hidden: u64,
    slot_indices: u64,
    slot_counts: u64,
    verify_row_cap: c_int,
    source_row: c_int,
    committed_len: c_int,
    _pad: c_int = 0,
};

pub const Kernels = struct {
    mod: cuda.Module,
    mm_mod: cuda.Module,
    mk: mm.Kernels,
    gather_prev_h: cuda.Function,
    rmsnorm: cuda.Function,
    add_rmsnorm: cuda.Function,
    slot0_fuse: cuda.Function,
    rope_cos_sin: cuda.Function,
    qkv_norm_rope_split: cuda.Function,
    gqa_bf16: cuda.Function,
    gqa_kv8: cuda.Function,
    gqa_split_bf16: cuda.Function,
    gqa_split_kv8: cuda.Function,
    gqa_split_bf16_q2: cuda.Function,
    gqa_split_kv8_q2: cuda.Function,
    gqa_split_bf16_q4: cuda.Function,
    gqa_split_kv8_q4: cuda.Function,
    gqa_split_bf16_mma: cuda.Function,
    gqa_split_kv8_mma: cuda.Function,
    gqa_split_bf16_s1_mma: cuda.Function,
    gqa_split_kv8_s1_mma: cuda.Function,
    gqa_split_kv8_s1_async: cuda.Function,
    gqa_split_merge: cuda.Function,
    attn_gate: cuda.Function,
    swiglu: cuda.Function,
    hc_kv_norm_rope: cuda.Function,
    hc_add_swiglu_qnorm_rope: cuda.Function,
    hc_add3: cuda.Function,
    hc_add3_conf_cond: cuda.Function,
    hc_add3_conf_sigmoid: cuda.Function,
    conf_sigmoid: cuda.Function,
    conf_cond: cuda.Function,
    argmax_vocab: cuda.Function,
    int4_screen_pack: cuda.Function,
    quantize_q8_1_bf16: cuda.Function,
    int4_screen_score_b1_cs: cuda.Function,
    int4_screen_score_b1_l2: cuda.Function,
    int4_screen_score_b4_cs: cuda.Function,
    int4_screen_score_b4_l2: cuda.Function,
    int4_screen_score_b8_cs: cuda.Function,
    int4_screen_score_b8_l2: cuda.Function,
    int4_screen_score_b16_cs: cuda.Function,
    int4_screen_score_b16_l2: cuda.Function,
    int4_screen_final: cuda.Function,
    capture_qsa_indices: cuda.Function,
    capture_qsa_indices_devpos: cuda.Function,
    capture_qsa_indices_lanes: cuda.Function,
    commit_qsa_indices: cuda.Function,
    commit_rows_batch: cuda.Function,

    pub fn load(d: *const cuda.Driver, ctx: *const cuda.Context) !Kernels {
        if (cuda.kernels.qwen4_moe_dfly2.len == 0 or cuda.kernels.glm_mm.len == 0)
            return error.DFly2QSAKernelsUnavailable;
        var m = try cuda.Module.load(d, cuda.kernels.qwen4_moe_dfly2);
        errdefer m.unload();
        var mm_m = try cuda.Module.load(d, cuda.kernels.glm_mm);
        errdefer mm_m.unload();
        return .{
            .mod = m,
            .mm_mod = mm_m,
            .mk = try mm.Kernels.load(mm_m, ctx),
            .gather_prev_h = try m.function("df2q_gather_prev_h"),
            .rmsnorm = try m.function("df2q_gemma_rmsnorm"),
            .add_rmsnorm = try m.function("df2q_gemma_add_rmsnorm"),
            .slot0_fuse = try m.function("df2q_slot0_fuse"),
            .rope_cos_sin = try m.function("df2q_rope_cos_sin"),
            .qkv_norm_rope_split = try m.function("df2q_qkv_norm_rope_split"),
            .gqa_bf16 = try m.function("df2q_gqa_bf16"),
            .gqa_kv8 = try m.function("df2q_gqa_kv8"),
            .gqa_split_bf16 = try m.function("df2q_gqa_split_bf16"),
            .gqa_split_kv8 = try m.function("df2q_gqa_split_kv8"),
            .gqa_split_bf16_q2 = try m.function("df2q_gqa_split_bf16_q2"),
            .gqa_split_kv8_q2 = try m.function("df2q_gqa_split_kv8_q2"),
            .gqa_split_bf16_q4 = try m.function("df2q_gqa_split_bf16_q4"),
            .gqa_split_kv8_q4 = try m.function("df2q_gqa_split_kv8_q4"),
            .gqa_split_bf16_mma = try m.function("df2q_gqa_split_bf16_mma"),
            .gqa_split_kv8_mma = try m.function("df2q_gqa_split_kv8_mma"),
            .gqa_split_bf16_s1_mma = try m.function("df2q_gqa_split_bf16_s1_mma"),
            .gqa_split_kv8_s1_mma = try m.function("df2q_gqa_split_kv8_s1_mma"),
            .gqa_split_kv8_s1_async = try m.function("df2q_gqa_split_kv8_s1_async"),
            .gqa_split_merge = try m.function("df2q_gqa_split_merge"),
            .attn_gate = try m.function("df2q_attn_gate"),
            .swiglu = try m.function("df2q_swiglu"),
            .hc_kv_norm_rope = try m.function("df2q_hc_kv_norm_rope"),
            .hc_add_swiglu_qnorm_rope = try m.function("df2q_hc_add_swiglu_qnorm_rope"),
            .hc_add3 = try m.function("df2q_hc_add3"),
            .hc_add3_conf_cond = try m.function("df2q_hc_add3_conf_cond"),
            .hc_add3_conf_sigmoid = try m.function("df2q_hc_add3_conf_sigmoid"),
            .conf_sigmoid = try m.function("df2q_conf_sigmoid"),
            .conf_cond = try m.function("df2q_conf_cond"),
            .argmax_vocab = try m.function("df2q_argmax_vocab"),
            .int4_screen_pack = try m.function("df2q_int4_screen_pack"),
            .quantize_q8_1_bf16 = try m.function("df2q_quantize_q8_1_bf16"),
            .int4_screen_score_b1_cs = try m.function("df2q_int4_screen_score_b1_cs"),
            .int4_screen_score_b1_l2 = try m.function("df2q_int4_screen_score_b1_l2"),
            .int4_screen_score_b4_cs = try m.function("df2q_int4_screen_score_b4_cs"),
            .int4_screen_score_b4_l2 = try m.function("df2q_int4_screen_score_b4_l2"),
            .int4_screen_score_b8_cs = try m.function("df2q_int4_screen_score_b8_cs"),
            .int4_screen_score_b8_l2 = try m.function("df2q_int4_screen_score_b8_l2"),
            .int4_screen_score_b16_cs = try m.function("df2q_int4_screen_score_b16_cs"),
            .int4_screen_score_b16_l2 = try m.function("df2q_int4_screen_score_b16_l2"),
            .int4_screen_final = try m.function("df2q_int4_screen_final"),
            .capture_qsa_indices = try m.function("df2q_capture_qsa_indices"),
            .capture_qsa_indices_devpos = try m.function("df2q_capture_qsa_indices_devpos"),
            .capture_qsa_indices_lanes = try m.function("df2q_capture_qsa_indices_lanes"),
            .commit_qsa_indices = try m.function("df2q_commit_qsa_indices"),
            .commit_rows_batch = try m.function("df2q_commit_rows_batch"),
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.mm_mod.unload();
        k.mod.unload();
    }
};

pub const DraftReq = struct {
    seq: *const prompt.Seq,
    slot: *const Slot,
    /// Anchor token `t_a` that will sit at position `anchor_pos` (`a = committed_len = seq.fed`).
    anchor: u32,
    /// 0-based position `a` of the anchor token (`== seq.fed`, `== r.position - 1`).
    anchor_pos: usize,
    /// Maximum proposals to emit (`1..=7`), clamped to cache room and depth.
    max_k: usize,
};

pub const DraftResult = struct {
    tokens: [NUM_PROPOSALS]u32 = undefined,
    probs: [NUM_PROPOSALS]f32 = @splat(1.0),
    count: usize = 0,
    clipped: bool = false,
};

// Optional draft projection only. The target verifier retains its own head.
const DraftInt4Head = struct {
    rows: usize,
    id_map: u64,
    k: cuda.int4.Kernels,
    buf: cuda.DeviceBuffer,
    screen_buf: ?cuda.DeviceBuffer = null,
    screen_wq: u64 = 0,
    screen_sc: u64 = 0,
    screen_scratch: ?cuda.DeviceBuffer = null,
    screen_x81: u64 = 0,
    screen_cand: u64 = 0,
    screen_tiles: usize = 0,
    screen_rows: usize = 0,
    screen_cache_l2: bool = false,
    calls: u64 = 0,

    fn fromEnv(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, dk: *const Kernels, l2_bytes: usize) !?DraftInt4Head {
        const path_raw = std.c.getenv("TF_DFLY2_INT4_HEAD");
        const hash_raw = std.c.getenv("TF_DFLY2_INT4_HEAD_SHA256");
        const count_raw = std.c.getenv("TF_DFLY2_INT4_ROWS");
        if (path_raw == null and hash_raw == null and count_raw == null) return null;
        const rows: usize = if (count_raw) |n| try std.fmt.parseInt(usize, std.mem.span(n), 10) else VOCAB;
        if (rows != VOCAB and rows != 32768 and rows != 49152 and rows != 65536) return error.InvalidDraftVocab;
        const map_offset = rows * (H / 2 + H / 128 * 2);
        const total_bytes = map_offset + (if (rows == VOCAB) 0 else rows * 4);
        const path = std.mem.span(path_raw orelse return error.MissingDraftHead);
        if (!std.fs.path.isAbsolute(path)) return error.InvalidDraftHeadPath;
        const hex = std.mem.span(hash_raw orelse return error.MissingDraftHeadHash);
        if (hex.len != 64) return error.InvalidDraftHeadHash;
        var expected: [32]u8 = undefined;
        _ = try std.fmt.hexToBytes(&expected, hex);
        const bytes = try @import("dfly2_head_file.zig").read(gpa, io, .cwd(), path, total_bytes, expected);
        defer gpa.free(bytes);
        if (rows != VOCAB) try @import("dfly2_head_file.zig").validateMap(bytes[map_offset..], rows, VOCAB);
        var k = try cuda.int4.Kernels.load(d);
        errdefer k.deinit();
        var buf = try cuda.DeviceBuffer.alloc(d, total_bytes);
        errdefer buf.free();
        try buf.upload(0, bytes);
        std.log.info("dfly2-qsa: draft W4A16 group=128 bytes={d} sha256={s}", .{ total_bytes, hex });
        if (rows != VOCAB) std.log.info("dfly2-qsa: draft-only shortlist rows={d}", .{rows});

        // 2-bit exact-rescoring screen over full W4A16 head (default ON when rows == VOCAB, opt-out TF_DFLY2_INT4_SCREEN=0).
        const want_screen = blk: {
            if (rows != VOCAB) break :blk false;
            if (std.c.getenv("TF_DFLY2_INT4_SCREEN")) |v| {
                if (std.mem.eql(u8, std.mem.span(v), "0")) break :blk false;
            }
            break :blk true;
        };
        const screen_rows: usize = blk: {
            if (rows != VOCAB) break :blk rows;
            if (std.c.getenv("TF_DFLY2_SCREEN_ROWS")) |v| {
                const req = std.fmt.parseInt(usize, std.mem.span(v), 10) catch break :blk @min(@as(usize, 98304), rows);
                if (req == 0 or req >= rows) break :blk rows;
                const aligned = (req / 128) * 128;
                break :blk @max(@as(usize, 32768), @min(aligned, rows));
            }
            // Verified zero-tau-loss L2-resident default (62.9 MiB < 50% of 128 MiB PRO 6000 L2).
            break :blk @min(@as(usize, 98304), rows);
        };
        var screen_buf: ?cuda.DeviceBuffer = null;
        var screen_scratch: ?cuda.DeviceBuffer = null;
        var screen_wq: u64 = 0;
        var screen_sc: u64 = 0;
        var screen_x81: u64 = 0;
        var screen_cand: u64 = 0;
        var screen_tiles: usize = 0;
        var screen_cache_l2: bool = false;
        if (want_screen) {
            const tiles = (screen_rows + 31) / 32;
            const nw4 = H / 64;
            const wq_bytes = tiles * nw4 * 32 * 16;
            const sc_bytes = tiles * nw4 * 32 * 4;
            screen_cache_l2 = (wq_bytes + sc_bytes) * 2 <= l2_bytes;
            var sbuf = try cuda.DeviceBuffer.alloc(d, wq_bytes + sc_bytes);
            errdefer sbuf.free();
            const x81_bytes: usize = MAX_BS * 64 * 48; // [MAX_BS][64] 16B-aligned X81 (49,152 B, 256B aligned)
            const cand_bytes: usize = MAX_BS * tiles * 4 * 8; // up to MAX_BS=16 batched 2-bit screen
            var sscr = try cuda.DeviceBuffer.alloc(d, x81_bytes + cand_bytes);
            errdefer sscr.free();
            try sscr.fill8(0, null);
            screen_wq = sbuf.ptr;
            screen_sc = sbuf.ptr + wq_bytes;
            screen_x81 = sscr.ptr;
            screen_cand = sscr.ptr + x81_bytes;
            screen_tiles = tiles;
            const n_groups: u64 = @intCast(screen_rows * (H / 32));
            const grid_x: u32 = @intCast((n_groups + 255) / 256);
            var pa: cuda.Args = .{};
            pa.add(buf.ptr);
            pa.add(buf.ptr + rows * (H / 2));
            pa.add(@as(c_int, @intCast(screen_rows)));
            pa.add(screen_wq);
            pa.add(screen_sc);
            try cuda.launch.launch(dk.int4_screen_pack, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, stream, &pa);
            try stream.synchronize();
            screen_buf = sbuf;
            screen_scratch = sscr;
            std.log.info("dfly2-qsa: draft W4A16 2-bit exact-rescoring screen enabled (rows={d}/{d}, tiles={d}, bytes={d}, cache_l2={}, l2_mib={d})", .{ screen_rows, rows, tiles, wq_bytes + sc_bytes, screen_cache_l2, l2_bytes / (1024 * 1024) });
        }
        return .{
            .k = k,
            .buf = buf,
            .rows = rows,
            .id_map = if (rows == VOCAB) 0 else buf.ptr + map_offset,
            .screen_buf = screen_buf,
            .screen_wq = screen_wq,
            .screen_sc = screen_sc,
            .screen_scratch = screen_scratch,
            .screen_x81 = screen_x81,
            .screen_cand = screen_cand,
            .screen_tiles = screen_tiles,
            .screen_rows = screen_rows,
            .screen_cache_l2 = screen_cache_l2,
        };
    }

    fn deinit(head: *DraftInt4Head) void {
        std.log.info("dfly2-qsa: draft W4A16 projections={d}", .{head.calls});
        if (head.screen_scratch) |*b| b.free();
        if (head.screen_buf) |*b| b.free();
        head.buf.free();
        head.k.deinit();
    }
};

const DraftGraphSlot = struct {
    exec: ?cuda.graph.Exec = null,
    h: u64 = 0,
    cond: bool = false,
    cap_k: usize = 0,
    delta: [7]u64 = @splat(0),
};

pub const Drafter = struct {
    int4_head: ?DraftInt4Head = null,
    gpa: std.mem.Allocator,
    io: std.Io,
    config: Config,
    k: Kernels,
    w: load_mod.Weights,
    scratch: cuda.DeviceBuffer,
    meta_buf: cuda.DeviceBuffer,
    out_buf: cuda.DeviceBuffer,
    embed_buf: cuda.DeviceBuffer,
    commit_buf: cuda.DeviceBuffer,
    host_meta: cuda.HostBuffer,
    host_out: cuda.HostBuffer,
    host_commit: cuda.HostBuffer,
    hc_stream: cuda.Stream,
    hc_fork_ev: cuda.Event,
    hc_join_ev: cuda.Event,
    hc_fork_on: bool = true,
    max_bs: usize,
    verify_cap: usize,
    kv8: bool,
    gqa_split: bool,
    gqa_mma: bool = true,
    s1_async: bool = false,
    sms: u32 = 0,
    l2_bytes: usize = 0,
    verify_graph_opt_in: bool = false,
    head_prof_on: bool = false,
    hc_guq_fused_opt_in: bool = false,
    hc_guq_fused_eligibility: hc_fusion.Eligibility = .disabled_default,
    hc_guq_fused: ?hc_fusion.Plan = null,
    split_buf: ?cuda.DeviceBuffer = null,
    split_po: u64 = 0,
    split_pm: u64 = 0,
    split_pl: u64 = 0,
    clip_threshold: ?f32,
    cum_clip: ?f32 = null,
    surv_alpha_env: f32 = 0.0,
    extra_high_on: bool = true,
    max_drafts_cap: usize = NUM_PROPOSALS,
    adaptive_on: bool = true,
    adaptive: cfg_mod.RegimePolicy = .{},
    log_enabled: bool,
    committed_logits_path: ?[]const u8,
    accept_log_path: ?[]const u8,
    mask_embed_ready: bool = false,
    stats: AcceptStats = .{},
    /// Exact resolved checkpoint file path (`.safetensors` or `.fitq`) for strict startup/shutdown logs.
    resolved_path: []u8 = &.{},
    /// Monotonic host execution dispatch proof counters (zero GPU sync / zero overhead).
    draft_batches: u64 = 0,
    // Graph state belongs to this drafter. All per-request IDs, positions and
    // KV pointers are read indirectly from the freshly staged device buffers.
    cu_ctx: cuda.abi.Context = null,
    draft_graph: bool = false,
    draft_graphs: [MAX_BS]DraftGraphSlot = @splat(.{}),
    graph_captures: u64 = 0,
    graph_replays: u64 = 0,

    prehead_batches: u64 = 0,
    prehead_checks: u64 = 0,
    prehead_projections: u64 = 0,
    bf16_linear_calls: u64 = 0,
    fitq_linear_calls: u64 = 0,
    gqa_control_calls: u64 = 0,
    gqa_split_calls: u64 = 0,
    hc_guq_fused_calls: u64 = 0,
    hc_guq_default_calls: u64 = 0,
    /// Snapshot of engine verify graph proof counters attached on shutdown before `deinit`.
    verify_proof: @import("dfly2_stage_prof.zig").VerifyGraphProof = .{},

    // Sliced device addresses inside `scratch`:
    verify_topk: u64, // [5][verify_cap][2051] i32
    verify_counts: u64, // [5][verify_cap] i32
    verify_hidden: u64, // [verify_cap][2048] bf16
    inv_freq: u64, // [32] f32
    mask_embed: u64, // [2048] bf16
    prev_h_batch: u64, // [max_bs][2048] bf16
    slot0_cat: u64, // [max_bs][4096] bf16
    eh_out: u64, // [max_bs][2048] bf16
    hidden: u64, // [max_bs * 8][2048] bf16
    norm_in: u64, // [max_bs * 8][2048] bf16
    hidden_pre: u64, // [max_bs * 8][2048] bf16
    h_norm: u64, // [max_bs * 8][2048] bf16
    cos32: u64, // [max_bs * 8][32] f32
    sin32: u64, // [max_bs * 8][32] f32
    qkv_out: u64, // [max_bs * 8][9216] bf16
    q8: u64, // [max_bs][16][8][256] bf16
    gate8: u64, // [max_bs * 8][4096] bf16
    attn8: u64, // [max_bs][16][8][256] bf16
    o_in8: u64, // [max_bs * 8][4096] bf16
    kloc8: u64, // [max_bs * 8][512] bf16
    vloc8: u64, // [max_bs * 8][512] bf16
    gu_out: u64, // [max_bs * 8][12288] bf16
    mlp_mid: u64, // [max_bs * 8][6144] bf16
    hc_kv_raw: u64, // [max_bs * 8][1024] bf16
    hc_kloc: u64, // [max_bs * 8][512] bf16
    hc_vloc: u64, // [max_bs * 8][512] bf16
    h_proj_all: u64, // [max_bs * 8][8192] bf16
    e_norm: u64, // [max_bs][2048] bf16
    e_proj: u64, // [max_bs][8192] bf16
    hc_swi: u64, // [max_bs][2048] bf16
    hc_down: u64, // [max_bs][2048] bf16
    hc_q1: u64, // [max_bs][16][1][256] bf16
    hc_attn_out: u64, // [max_bs][16][1][256] bf16
    hc_o_out: u64, // [max_bs][2048] bf16
    hc_h: u64, // [max_bs][2048] bf16
    draft_logits: u64, // [max_bs][248320] bf16
    mm_part: u64, // glm_mm split-K fp32 partials
    // Compact metadata arrays on device:
    dev_ids: u64, // [max_bs] u32
    dev_pos: u64, // [max_bs] i32
    dev_prev_h_ptrs: u64, // [max_bs] u64
    dev_kv_ptrs: u64, // [5][2 * max_bs] u64
    dev_idx_ptrs: u64, // [5][max_bs] u64
    dev_cnt_ptrs: u64, // [5][max_bs] u64
    dev_cum_clip: u64, // f32
    dev_max_k: u64, // u32
    dev_surv_alpha: u64, // f32
    dev_extra_cnt: u64, // [max_bs] u32
    dev_extra_rows: u64, // [max_bs][64] u32
    dev_tok_out: u64, // [NUM_PROPOSALS][max_bs] u32
    dev_gate: u64,
    graph_projections: u64 = 0,
    graph_gated_batches: u64 = 0,
    dev_conf_out: u64, // [NUM_PROPOSALS][max_bs] f32

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        ctx: *const cuda.Context,
        stream: cuda.Stream,
        dir: []const u8,
        kv8: bool,
        target: ?core.fitq.Target,
        target_fk: ?*const cuda.fitq.Kernels,
    ) !*Drafter {
        const clip_th = try cfg_mod.clipThresholdFromEnv();
        const cum_clip = try cfg_mod.cumClipFromEnv();
        const surv_alpha_env = (try cfg_mod.survAlphaFromEnv()) orelse 0.0;
        const extra_high_on = if (std.c.getenv("TF_DFLY2_EXTRA_HIGH_IDS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const fitq_mode = try cfg_mod.fitqMode();
        const verify_graph_opt_in = try cfg_mod.verifyGraphEnabled();
        const head_prof_on = try cfg_mod.headProfEnabled();
        const hc_guq_fused_opt_in = try cfg_mod.hcGuqFusedEnabled();
        const adaptive_env = try cfg_mod.adaptiveEnabled();
        const draft_graph_mode = try cfg_mod.draftGraphMode();
        const ckpt_kind = try load_mod.resolveCheckpointKind(io, dir, fitq_mode);
        const cfg = try cfg_mod.loadConfigForCheckpoint(gpa, io, dir, ckpt_kind == .fitq);
        var k = try Kernels.load(d, ctx);
        errdefer k.deinit();
        var w = switch (ckpt_kind) {
            .bf16 => try load_mod.loadWeights(gpa, io, d, stream, &k.mk, dir, cfg),
            .fitq => try fitq_mod.loadWeights(gpa, io, d, stream, dir, cfg, target, target_fk),
        };
        errdefer w.deinit();
        const resolved_path: []u8 = switch (ckpt_kind) {
            .bf16 => try load_mod.resolveSafetensorsPath(gpa, io, dir),
            .fitq => try gpa.dupe(u8, w.fitq.?.resolved_path),
        };
        errdefer gpa.free(resolved_path);

        const max_bs = MAX_BS;
        const vcap = max_bs * BLOCK;
        const total_scratch = try load_mod.deviceScratchBytesFor(cfg, max_bs);
        var sc = try cuda.DeviceBuffer.alloc(d, @intCast(total_scratch));
        errdefer sc.free();
        try sc.fill8(0, null);
        var dev_sms_raw: c_int = 0;
        if (d.api.cuDeviceGetAttribute(&dev_sms_raw, .multiprocessor_count, ctx.device) != 0 or dev_sms_raw < 0) dev_sms_raw = 0;
        const dev_sms: u32 = if (dev_sms_raw > 0) @intCast(dev_sms_raw) else if (target_fk) |fk| fk.sms else if (w.fitq) |fs| fs.kernels().sms else 0;
        var dev_l2_raw: c_int = 0;
        if (d.api.cuDeviceGetAttribute(&dev_l2_raw, .l2_cache_size, ctx.device) != 0 or dev_l2_raw < 0) dev_l2_raw = 0;
        const gqa_mma = if (std.c.getenv("TF_DFLY2_GQA_MMA")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const s1_async = if (std.c.getenv("TF_DFLY2_S1_ASYNC")) |v|
            !std.mem.eql(u8, std.mem.span(v), "0")
        else
            s1AsyncDefaultForSms(dev_sms, gqa_mma);
        var meta_buf = try cuda.DeviceBuffer.alloc(d, @sizeOf(DraftMeta));
        errdefer meta_buf.free();
        try meta_buf.fill8(0, null);
        var out_buf = try cuda.DeviceBuffer.alloc(d, @sizeOf(DraftOut));
        errdefer out_buf.free();
        try out_buf.fill8(0, null);
        var embed_buf = try cuda.DeviceBuffer.alloc(d, max_bs * wt.streams * H * 2);
        errdefer embed_buf.free();
        var commit_buf = try cuda.DeviceBuffer.alloc(d, 64 * @sizeOf(CommitJob));
        errdefer commit_buf.free();
        var host_meta = try cuda.HostBuffer.alloc(d, @sizeOf(DraftMeta));
        errdefer host_meta.free();
        var host_out = try cuda.HostBuffer.alloc(d, @sizeOf(DraftOut));
        errdefer host_out.free();
        var host_commit = try cuda.HostBuffer.alloc(d, 64 * @sizeOf(CommitJob));
        errdefer host_commit.free();
        var hc_stream = try cuda.Stream.init(d, true);
        errdefer hc_stream.deinit();
        var hc_fork_ev = try cuda.Event.init(d, false);
        errdefer hc_fork_ev.deinit();
        var hc_join_ev = try cuda.Event.init(d, false);
        errdefer hc_join_ev.deinit();
        const hc_fork_on = if (std.c.getenv("TF_DFLY2_HC_FORK")) |v|
            !std.mem.eql(u8, std.mem.span(v), "0")
        else
            hcForkDefaultForSms(dev_sms);

        const gqa_split = cfg_mod.gqaSplitEnabled();
        var split_buf: ?cuda.DeviceBuffer = if (gqa_split) try cuda.DeviceBuffer.alloc(d, SPLIT_TOTAL_BYTES) else null;
        errdefer if (split_buf) |*sb| sb.free();
        const split_po: u64 = if (split_buf) |sb| sb.ptr else 0;
        const split_pm: u64 = if (split_buf) |sb| sb.ptr + SPLIT_PO_BYTES else 0;
        const split_pl: u64 = if (split_buf) |sb| sb.ptr + SPLIT_PO_BYTES + SPLIT_PM_BYTES else 0;

        const self = try gpa.create(Drafter);
        errdefer gpa.destroy(self);

        const has_explicit_max_drafts = std.c.getenv("TF_DFLY2_MAX_DRAFTS") != null;
        const max_drafts_cap: usize = blk: {
            if (std.c.getenv("TF_DFLY2_MAX_DRAFTS")) |v| {
                const req = std.fmt.parseInt(usize, std.mem.span(v), 10) catch break :blk NUM_PROPOSALS;
                break :blk @max(@as(usize, 1), @min(req, NUM_PROPOSALS));
            }
            break :blk NUM_PROPOSALS;
        };
        // Explicit clipping or max_drafts env overrides take precedence over adaptive policy.
        const adaptive_on = adaptive_env and clip_th == null and cum_clip == null and !has_explicit_max_drafts;
        const adaptive_policy = cfg_mod.RegimePolicy.fromEnvForSms(dev_sms);
        const lay = try load_mod.ScratchLayout.compute(cfg, max_bs, @as(u64, @intCast(sc.len)));
        self.* = .{
            .gpa = gpa,
            .io = io,
            .config = cfg,
            .k = k,
            .w = w,
            .scratch = sc,
            .meta_buf = meta_buf,
            .out_buf = out_buf,
            .embed_buf = embed_buf,
            .commit_buf = commit_buf,
            .host_meta = host_meta,
            .host_out = host_out,
            .host_commit = host_commit,
            .hc_stream = hc_stream,
            .hc_fork_ev = hc_fork_ev,
            .hc_join_ev = hc_join_ev,
            .hc_fork_on = hc_fork_on,
            .max_bs = max_bs,
            .verify_cap = vcap,
            .kv8 = kv8,
            .gqa_split = gqa_split,
            .gqa_mma = gqa_mma,
            .s1_async = s1_async,
            .sms = dev_sms,
            .l2_bytes = @intCast(dev_l2_raw),
            .verify_graph_opt_in = verify_graph_opt_in,
            .head_prof_on = head_prof_on,
            .hc_guq_fused_opt_in = hc_guq_fused_opt_in,
            .split_buf = split_buf,
            .split_po = split_po,
            .split_pm = split_pm,
            .split_pl = split_pl,
            .clip_threshold = clip_th,
            .cum_clip = cum_clip,
            .surv_alpha_env = surv_alpha_env,
            .extra_high_on = extra_high_on,
            .max_drafts_cap = max_drafts_cap,
            .adaptive_on = adaptive_on,
            .adaptive = adaptive_policy,
            .log_enabled = cfg_mod.logEnabled(),
            .committed_logits_path = cfg_mod.committedLogitsPath(),
            .accept_log_path = cfg_mod.acceptLogPath(),
            .resolved_path = resolved_path,
            .verify_topk = sc.ptr + lay.verify_topk,
            .verify_counts = sc.ptr + lay.verify_counts,
            .verify_hidden = sc.ptr + lay.verify_hidden,
            .inv_freq = sc.ptr + lay.inv_freq,
            .mask_embed = sc.ptr + lay.mask_embed,
            .prev_h_batch = sc.ptr + lay.prev_h_batch,
            .slot0_cat = sc.ptr + lay.slot0_cat,
            .eh_out = sc.ptr + lay.eh_out,
            .hidden = sc.ptr + lay.hidden,
            .norm_in = sc.ptr + lay.norm_in,
            .hidden_pre = sc.ptr + lay.hidden_pre,
            .h_norm = sc.ptr + lay.h_norm,
            .cos32 = sc.ptr + lay.cos32,
            .sin32 = sc.ptr + lay.sin32,
            .qkv_out = sc.ptr + lay.qkv_out,
            .q8 = sc.ptr + lay.q8,
            .gate8 = sc.ptr + lay.gate8,
            .attn8 = sc.ptr + lay.attn8,
            .o_in8 = sc.ptr + lay.o_in8,
            .kloc8 = sc.ptr + lay.kloc8,
            .vloc8 = sc.ptr + lay.vloc8,
            .gu_out = sc.ptr + lay.gu_out,
            .mlp_mid = sc.ptr + lay.mlp_mid,
            .hc_kv_raw = sc.ptr + lay.hc_kv_raw,
            .hc_kloc = sc.ptr + lay.hc_kloc,
            .hc_vloc = sc.ptr + lay.hc_vloc,
            .h_proj_all = sc.ptr + lay.h_proj_all,
            .e_norm = sc.ptr + lay.e_norm,
            .e_proj = sc.ptr + lay.e_proj,
            .hc_swi = sc.ptr + lay.hc_swi,
            .hc_down = sc.ptr + lay.hc_down,
            .hc_q1 = sc.ptr + lay.hc_q1,
            .hc_attn_out = sc.ptr + lay.hc_attn_out,
            .hc_o_out = sc.ptr + lay.hc_o_out,
            .hc_h = sc.ptr + lay.hc_h,
            .draft_logits = sc.ptr + lay.draft_logits,
            .mm_part = sc.ptr + lay.mm_part,
            .dev_ids = meta_buf.ptr + @offsetOf(DraftMeta, "ids"),
            .dev_pos = meta_buf.ptr + @offsetOf(DraftMeta, "pos"),
            .dev_prev_h_ptrs = meta_buf.ptr + @offsetOf(DraftMeta, "prev_h_ptrs"),
            .dev_kv_ptrs = meta_buf.ptr + @offsetOf(DraftMeta, "kv_ptrs"),
            .dev_idx_ptrs = meta_buf.ptr + @offsetOf(DraftMeta, "idx_ptrs"),
            .dev_cnt_ptrs = meta_buf.ptr + @offsetOf(DraftMeta, "cnt_ptrs"),
            .dev_cum_clip = meta_buf.ptr + @offsetOf(DraftMeta, "cum_clip"),
            .dev_max_k = meta_buf.ptr + @offsetOf(DraftMeta, "max_k"),
            .dev_surv_alpha = meta_buf.ptr + @offsetOf(DraftMeta, "surv_alpha"),
            .dev_extra_cnt = meta_buf.ptr + @offsetOf(DraftMeta, "extra_cnt"),
            .dev_extra_rows = meta_buf.ptr + @offsetOf(DraftMeta, "extra_rows"),
            .dev_tok_out = out_buf.ptr + @offsetOf(DraftOut, "tok"),
            .dev_conf_out = out_buf.ptr + @offsetOf(DraftOut, "conf"),
            .dev_gate = sc.ptr + lay.dev_gate,
            .cu_ctx = ctx.handle,
        };

        // Plan all 25 FITQ dense projection calls once scratch addresses are carved.
        if (self.w.fitq != null) try fitq_mod.planKit(gpa, d, self);

        // Opt-in exact fused `t6` hidden-correction `guq` plan (strictly OFF by default; unsupported shapes stay untouched).
        self.hc_guq_fused_eligibility = hc_fusion.checkEligibility(hc_guq_fused_opt_in, self.w.hc.guq, self.e_proj, @intCast(self.max_bs));
        if (self.hc_guq_fused_eligibility == .eligible) {
            self.hc_guq_fused = try hc_fusion.Plan.init(d, self.w.fitq.?.kernels(), self.w.hc.guq.?, self.e_proj, @intCast(self.max_bs));
        }
        errdefer if (self.hc_guq_fused) |*p| p.deinit();
        self.int4_head = try DraftInt4Head.fromEnv(gpa, io, d, stream, &self.k, self.l2_bytes);
        errdefer if (self.int4_head) |*h| h.deinit();
        if (draft_graph_mode) |dg| {
            if (dg) {
                if (self.int4_head == null or self.w.fitq == null) return error.InvalidDraftGraph;
                self.draft_graph = true;
            } else {
                self.draft_graph = false;
            }
        } else {
            // Default ON whenever FITQ drafter + external W4A16 head are active.
            self.draft_graph = (self.int4_head != null and self.w.fitq != null);
        }

        // Precompute partial RoPE (0.25 -> 64 dims -> 32 pairs) inverse frequencies on host & upload once.
        var freqs: [HALF]f32 = undefined;
        const rot_dim: f64 = @floatFromInt(HALF * 2);
        const theta: f64 = @floatCast(cfg.rope_theta);
        for (0..HALF) |i| {
            const exp: f64 = @as(f64, @floatFromInt(2 * i)) / rot_dim;
            freqs[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp));
        }
        try sc.upload(@intCast(self.inv_freq - sc.ptr), std.mem.sliceAsBytes(&freqs));
        try stream.synchronize();

        const stage_prof_on = @import("dfly2_stage_prof.zig").enabled();
        if (self.w.fitq) |fs| {
            const mib = 1024.0 * 1024.0;
            const sha_hex = std.fmt.bytesToHex(fs.weights_sha256, .lower);
            const guq_sum = if (fs.kit) |*kit| blk: {
                const tab = kit.table(self.w.hc.guq.?.ms[0].m.w, self.e_proj) catch break :blk cuda.fitq.dense.Kit.TableSummary{};
                break :blk kit.summarizeTable(tab);
            } else cuda.fitq.dense.Kit.TableSummary{};
            const down_sum = if (fs.kit) |*kit| blk: {
                const tab = kit.table(self.w.hc.down.fitq.ms[0].m.w, self.hc_down) catch break :blk cuda.fitq.dense.Kit.TableSummary{};
                break :blk kit.summarizeTable(tab);
            } else cuda.fitq.dense.Kit.TableSummary{};
            const o_sum = if (fs.kit) |*kit| blk: {
                const tab = kit.table(self.w.hc.o.fitq.ms[0].m.w, self.hc_o_out) catch break :blk cuda.fitq.dense.Kit.TableSummary{};
                break :blk kit.summarizeTable(tab);
            } else cuda.fitq.dense.Kit.TableSummary{};
            std.log.info(
                "dfly2-qsa: loaded FITQ ({s}) drafter from {s} (resolved_file={s}, fitq_weights_sha256={s}, weight_path=fitq, linear_code={s}, linear_dispatch=cuda_fitq_dense_kit, layers=23/27/31/35/39, B8, kv8={}, gqa_split={}, gqa_kernel_path={s}, verify_graph_opt_in={}, stage_prof_on={}, head_prof_on={}, clip_on={}, clip={d:.3}, hc_concat=true, hc_max_rot_in={d}, fitq_linear_tensors={d}, fitq_exact_tensors={d}, fitq_sign_vectors={d}, packed_mib={d:.2}, dev_weights_mib={d:.2}, dev_exact_mib={d:.2}, dense_kit_mib={d:.2}, scratch_mib={d:.2}, borrowed_target_fk={}, persistent_drafter_kv=0B)",
                .{
                    fs.code.name(),
                    dir,
                    self.resolved_path,
                    &sha_hex,
                    fs.code.name(),
                    kv8,
                    gqa_split,
                    self.gqaKernelPath(),
                    verify_graph_opt_in,
                    stage_prof_on,
                    head_prof_on,
                    clip_th != null,
                    clip_th orelse 0.0,
                    fs.summary.hc_max_rot_in,
                    fs.summary.linear_count,
                    fs.summary.exact_count,
                    fs.summary.sign_count,
                    @as(f64, @floatFromInt(fs.summary.packed_storage_bytes)) / mib,
                    @as(f64, @floatFromInt(fs.device_weight_bytes)) / mib,
                    @as(f64, @floatFromInt(self.w.buf.len)) / mib,
                    @as(f64, @floatFromInt(fs.denseKitBytes())) / mib,
                    @as(f64, @floatFromInt(self.scratch.len)) / mib,
                    fs.borrowed_fk != null,
                },
            );
            std.log.info(
                "dfly2-qsa: fitq head dispatch plan (linear_code={s}, hc_guq_launches={d}, hc_guq_produces={d}, hc_guq_rot4096={d}, hc_guq_wide={d}, hc_guq_u4v={d}, hc_guq_units_r1={d}..{d}, hc_down_launches={d}, hc_down_rot2048={d}, hc_down_units_r1={d}, hc_o_launches={d}, hc_o_rot4096={d}, hc_o_units_r1={d}, hc_guq_fused_opt_in={}, hc_guq_fused_active={}, hc_guq_fused_reason={s}, hc_guq_fused_mib={d:.2}, hc_guq_fused_units={d})",
                .{
                    fs.code.name(),
                    guq_sum.launches,
                    guq_sum.produces,
                    guq_sum.rot4096_produces,
                    guq_sum.wide_launches,
                    guq_sum.u4v_launches,
                    guq_sum.min_units_r1,
                    guq_sum.max_units_r1,
                    down_sum.launches,
                    down_sum.rot2048_produces,
                    down_sum.max_units_r1,
                    o_sum.launches,
                    o_sum.rot4096_produces,
                    o_sum.max_units_r1,
                    self.hc_guq_fused_opt_in,
                    self.hc_guq_fused != null,
                    @tagName(self.hc_guq_fused_eligibility),
                    @as(f64, @floatFromInt(if (self.hc_guq_fused) |*p| p.bytes() else 0)) / mib,
                    if (self.hc_guq_fused) |p| p.total_units else 0,
                },
            );
        } else {
            std.log.info(
                "dfly2-qsa: loaded BF16 drafter from {s} (resolved_file={s}, weight_path=bf16, linear_code=bf16, linear_dispatch=glm_mm_bf16, layers=23/27/31/35/39, B8, kv8={}, gqa_split={}, gqa_kernel_path={s}, verify_graph_opt_in={}, stage_prof_on={}, head_prof_on={}, hc_guq_fused_opt_in={}, hc_guq_fused_reason={s}, clip_on={}, clip={d:.3}, persistent_drafter_kv=0B)",
                .{ dir, self.resolved_path, kv8, gqa_split, self.gqaKernelPath(), verify_graph_opt_in, stage_prof_on, head_prof_on, self.hc_guq_fused_opt_in, @tagName(self.hc_guq_fused_eligibility), clip_th != null, clip_th orelse 0.0 },
            );
        }
        return self;
    }

    pub fn weightPathName(dr: *const Drafter) []const u8 {
        return if (dr.w.fitq != null) "fitq" else "bf16";
    }

    pub fn linearCodeName(dr: *const Drafter) []const u8 {
        return if (dr.w.fitq) |fs| fs.code.name() else "bf16";
    }

    pub fn linearDispatchName(dr: *const Drafter) []const u8 {
        return if (dr.w.fitq != null) "cuda_fitq_dense_kit" else "glm_mm_bf16";
    }

    pub fn gqaKernelPath(dr: *const Drafter) []const u8 {
        return if (dr.gqa_split) "split_k" else "control_serial";
    }

    pub fn screenRows(dr: *const Drafter) usize {
        if (dr.int4_head) |h| {
            if (h.screen_buf != null) return h.screen_rows;
        }
        return VOCAB;
    }

    pub fn setVerifyProof(dr: *Drafter, proof: @import("dfly2_stage_prof.zig").VerifyGraphProof) void {
        dr.verify_proof = proof;
    }

    fn callCounts(dr: *Drafter) [7]u64 {
        return .{ dr.fitq_linear_calls, dr.bf16_linear_calls, dr.gqa_split_calls, dr.gqa_control_calls, dr.hc_guq_default_calls, dr.hc_guq_fused_calls, if (dr.int4_head) |h| h.calls else 0 };
    }
    fn countReplay(dr: *Drafter, delta: [7]u64) void {
        dr.fitq_linear_calls += delta[0];
        dr.bf16_linear_calls += delta[1];
        dr.gqa_split_calls += delta[2];
        dr.gqa_control_calls += delta[3];
        dr.hc_guq_default_calls += delta[4];
        dr.hc_guq_fused_calls += delta[5];
        dr.int4_head.?.calls += delta[6];
        dr.graph_replays += 1;
    }

    pub fn deinit(dr: *Drafter) void {
        for (&dr.draft_graphs) |*slot| {
            if (slot.exec) |*exec| exec.deinit();
        }
        if (dr.graph_gated_batches > 0) std.log.info("dfly2-qsa: device gate batches={d} scheduled={d} projections={d}", .{ dr.graph_gated_batches, dr.graph_gated_batches * NUM_PROPOSALS, dr.graph_projections });
        if (dr.draft_graph) std.log.info("dfly2-qsa: draft graph captures={d} replays={d} batches={d}", .{ dr.graph_captures, dr.graph_replays, dr.draft_batches });
        if (dr.draft_batches > 0 or dr.verify_proof.dfly2_total > 0) {
            const vp = dr.verify_proof;
            std.log.info(
                "dfly2-qsa: shutdown dispatch summary (weight_path={s}, linear_code={s}, linear_dispatch={s}, gqa_kernel_path={s}, kv8={}, verify_graph_opt_in={}, head_prof_on={}, draft_batches={d}, bf16_linear_calls={d}, fitq_linear_calls={d}, gqa_control_calls={d}, gqa_split_calls={d}, rounds={d}, proposed={d}, accepted={d}, verify_dfly2_total={d}, verify_dfly2_window={d}, verify_dfly2_shared={d}, verify_graph_captures={d}, verify_graph_replays={d}, verify_graph_updates={d}, verify_eagers_first={d}, verify_eagers_bypass={d}, verify_fallbacks={d}, verify_last_mode={s}, verify_last_reason={s})",
                .{
                    dr.weightPathName(),
                    dr.linearCodeName(),
                    dr.linearDispatchName(),
                    dr.gqaKernelPath(),
                    dr.kv8,
                    dr.verify_graph_opt_in,
                    dr.head_prof_on,
                    dr.draft_batches,
                    dr.bf16_linear_calls,
                    dr.fitq_linear_calls,
                    dr.gqa_control_calls,
                    dr.gqa_split_calls,
                    dr.stats.rounds,
                    dr.stats.proposed,
                    dr.stats.accepted,
                    vp.dfly2_total,
                    vp.dfly2_window_total,
                    vp.dfly2_shared_total,
                    vp.graph_captures,
                    vp.graph_replays,
                    vp.graph_updates,
                    vp.eagers_first_sighting,
                    vp.eagers_bypassed,
                    vp.fallbacks,
                    @tagName(vp.last_mode),
                    vp.last_reason,
                },
            );
            if (dr.prehead_batches != 0) {
                std.log.info("dfly2-qsa: prehead batches={d} checks={d} projections={d}", .{
                    dr.prehead_batches, dr.prehead_checks, dr.prehead_projections,
                });
            }
            if (dr.w.fitq != null or dr.hc_guq_fused_opt_in) {
                std.log.info(
                    "dfly2-qsa: hc_guq dispatch summary (hc_guq_fused_opt_in={}, hc_guq_fused_active={}, hc_guq_fused_reason={s}, hc_guq_fused_calls={d}, hc_guq_default_calls={d})",
                    .{
                        dr.hc_guq_fused_opt_in,
                        dr.hc_guq_fused != null,
                        @tagName(dr.hc_guq_fused_eligibility),
                        dr.hc_guq_fused_calls,
                        dr.hc_guq_default_calls,
                    },
                );
            }
        }
        if (dr.resolved_path.len > 0) dr.gpa.free(dr.resolved_path);
        if (dr.int4_head) |*h| h.deinit();
        if (dr.hc_guq_fused) |*p| p.deinit();
        if (dr.split_buf) |*sb| sb.free();
        dr.hc_join_ev.deinit();
        dr.hc_fork_ev.deinit();
        dr.hc_stream.deinit();
        dr.host_commit.free();
        dr.host_out.free();
        dr.host_meta.free();
        dr.commit_buf.free();
        dr.embed_buf.free();
        dr.out_buf.free();
        dr.meta_buf.free();
        dr.scratch.free();
        dr.w.deinit();
        dr.k.deinit();
        dr.gpa.destroy(dr);
    }

    /// Build a `CaptureHook` writing into this drafter's verify/prefill scratch buffer.
    pub fn captureHook(dr: *const Drafter, row_cap: usize, last_only: bool) CaptureHook {
        const allow_graph = !last_only and dr.verify_graph_opt_in;
        return .{
            .capture_fn = dr.k.capture_qsa_indices,
            .capture_devpos_fn = if (allow_graph) dr.k.capture_qsa_indices_devpos else null,
            .capture_lanes_fn = if (allow_graph) dr.k.capture_qsa_indices_lanes else null,
            .topk_out = dr.verify_topk,
            .counts_out = dr.verify_counts,
            .hidden_out = dr.verify_hidden,
            .row_cap = @min(row_cap, dr.verify_cap),
            .last_only = last_only,
            .graph_opt_in = allow_graph,
        };
    }

    /// Commit row `source_row` (0 on final prefill chunk, `row0 + kept - 1` after verify) into `slot`.
    /// Clamps every upper-five QSA index strictly `< committed_len` so rejected/future positions can never leak.
    pub fn commitRow(
        dr: *const Drafter,
        stream: cuda.Stream,
        slot: *Slot,
        row_cap: usize,
        source_row: usize,
        committed_len: usize,
    ) !void {
        if (committed_len == 0 or source_row >= row_cap) return error.DFly2QSACaptureOverflow;
        const d = stream.d;
        // 1. Copy post-final-mixer hidden row `h_{committed_len - 1}` into slot.hiddenPtr().
        try d.check(
            d.api.cuMemcpyDtoDAsync_v2(
                slot.hiddenPtr(),
                dr.verify_hidden + @as(u64, source_row * H * 2),
                H * 2,
                stream.handle,
            ),
            "cuMemcpyDtoDAsync",
        );
        // 2. Commit & strictly clamp all 5 upper QSA index lists `< committed_len`.
        var args: cuda.Args = .{};
        args.add(dr.verify_topk);
        args.add(dr.verify_counts);
        args.add(@as(c_int, @intCast(row_cap)));
        args.add(@as(c_int, @intCast(source_row)));
        args.add(@as(c_int, @intCast(committed_len)));
        args.add(slot.indicesPtr());
        args.add(slot.countsPtr());
        args.add(@as(c_int, @intCast(cap_mod.max_selected)));
        try cuda.launch.launch(
            dr.k.commit_qsa_indices,
            .{ .grid = .{ .x = cap_mod.num_layers }, .block = .{ .x = 256 } },
            stream,
            &args,
        );
        slot.source_pos = committed_len - 1;
        slot.valid = true;
    }

    /// Batched commit of surviving hidden rows + 5 upper QSA index lists across `jobs.len` streams in one launch
    /// via pinned `host_commit` -> `commit_buf` async H2D (zero stack staging copies).
    pub fn commitRowsBatch(
        dr: *Drafter,
        stream: cuda.Stream,
        jobs: []const CommitJob,
    ) !void {
        const n = jobs.len;
        if (n == 0) return;
        if (n > 64) return error.DFly2QSABatchOverflow;
        const dst_jobs = dr.host_commit.slice(CommitJob)[0..n];
        @memcpy(dst_jobs, jobs);
        try stream.d.check(
            stream.d.api.cuMemcpyHtoDAsync_v2(dr.commit_buf.ptr, dr.host_commit.bytes.ptr, n * @sizeOf(CommitJob), stream.handle),
            "cuMemcpyHtoDAsync",
        );
        var args: cuda.Args = .{};
        args.add(dr.verify_topk);
        args.add(dr.verify_counts);
        args.add(dr.verify_hidden);
        args.add(dr.commit_buf.ptr);
        args.add(@as(c_int, @intCast(cap_mod.max_selected)));
        try cuda.launch.launch(
            dr.k.commit_rows_batch,
            .{ .grid = .{ .x = @intCast(n), .y = cap_mod.num_layers + 1 }, .block = .{ .x = 256 } },
            stream,
            &args,
        );
    }

    /// Run one DFly2-QSA B8 drafting round over `reqs[0..B]` (`1 <= B <= max_bs`), reading target
    /// upper-five QSA KV caches (`seq.kc[5..10]`, `seq.vc[5..10]`) strictly read-only.
    pub fn draftBatch(
        dr: *Drafter,
        comptime Tri: type,
        e: *prompt.Engine,
        tri: Tri,
        reqs: []const DraftReq,
        outs: []DraftResult,
    ) !void {
        const B = reqs.len;
        if (B == 0) return;
        if (B > dr.max_bs or outs.len < B) return error.DFly2QSABatchOverflow;
        for (reqs) |q| {
            if (!q.slot.valid) return error.DFly2QSASlotInvalid;
            if (q.seq.kc.len < 10 or q.seq.vc.len < 10) return error.DFly2QSABadLayerMap;
        }
        // Async rollback-draft overlap: when int4_head is active and stage_prof is off, draftBatch uses its own
        // 256 KiB `dr.embed_buf` and never touches engine scratch or GDN state, allowing 36-layer GDN/PLE rollback
        // on `side.stream` to overlap 100% in parallel with DFly2 drafting on `e.stream` (joined before next verify).
        const overlap_rollback = dr.int4_head != null and e.stage_prof == null;
        if (!overlap_rollback) try e.joinRollback();
        const st = e.stream.*;
        const d = st.d;
        const sc: *batch.Scratch = if (overlap_rollback and e.batch_s != null) &(e.batch_s.?) else try e.reserve(@max(B * BLOCK, 16));
        const emb_ptr: u64 = dr.embed_buf.ptr;

        // 0. Lazily materialize `mask_embed` once from target's frozen embedding table (stream 0).
        if (!dr.mask_embed_ready) {
            if (e.stage_prof) |sp| sp.noteMaskEmbedInit(sp.currentSlice());
            const mid = [_]u32{dr.config.mask_token_id};
            try uploadAsync(st, dr.dev_ids, std.mem.sliceAsBytes(&mid));
            try tri.embedRows(e.table.view(), dr.dev_ids, emb_ptr, H, wt.streams, 1);
            try copyAsync(st, dr.mask_embed, emb_ptr, H * 2);
            dr.mask_embed_ready = true;
        }

        // 1. Stage all per-batch metadata (including prev_h_ptrs & dynamic adaptive cum_clip/max_k) in ONE pinned H2D upload.
        var h2d_span_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
        if (e.stage_prof) |sp| h2d_span_opt = sp.beginGpu(.copies_h2d, st, .main);
        const cap_k: usize = if (dr.adaptive_on) dr.adaptive.batchCapK(B) else dr.max_drafts_cap;
        const c1_dec: cfg_mod.AdaptiveDecision = if (dr.adaptive_on)
            dr.adaptive.decide(B, reqs[0].anchor_pos, reqs[0].slot.tau_ema)
        else
            .{ .cum_clip = dr.cum_clip orelse 0.0, .max_k = cap_k, .surv_alpha = dr.surv_alpha_env };
        const c1_eff_k: usize = @min(@min(reqs[0].max_k, NUM_PROPOSALS), @min(c1_dec.max_k, cap_k));
        const meta: *DraftMeta = @ptrCast(@alignCast(dr.host_meta.bytes.ptr));
        const use_extra_high = dr.extra_high_on and dr.screenRows() < VOCAB;
        for (reqs, 0..) |q, bi| {
            meta.ids[bi] = q.anchor;
            meta.pos[bi] = @intCast(q.anchor_pos);
            meta.prev_h_ptrs[bi] = q.slot.hiddenPtr();
            if (use_extra_high) {
                const ec: usize = @min(@as(usize, q.slot.extra_high_n), cap_mod.max_extra_high_ids);
                meta.extra_cnt[bi] = @intCast(ec);
                if (ec > 0) @memcpy(meta.extra_rows[bi][0..ec], q.slot.extra_high_ids[0..ec]);
            } else {
                meta.extra_cnt[bi] = 0;
            }
            for (0..5) |li| {
                const ai = dr.config.targetAttnIndex(li); // 5..9
                meta.kv_ptrs[li][2 * bi] = q.seq.kc[ai].ptr;
                meta.kv_ptrs[li][2 * bi + 1] = q.seq.vc[ai].ptr;
                meta.idx_ptrs[li][bi] = q.slot.layerIndicesPtr(li);
                meta.cnt_ptrs[li][bi] = q.slot.countsPtr() + @as(u64, li * 4);
            }
        }
        meta.cum_clip = c1_dec.cum_clip;
        meta.max_k = @intCast(c1_eff_k);
        meta.surv_alpha = c1_dec.surv_alpha;
        meta._pad = 0;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(dr.meta_buf.ptr, dr.host_meta.bytes.ptr, @sizeOf(DraftMeta), st.handle), "cuMemcpyHtoDAsync");
        if (e.stage_prof) |sp| {
            if (h2d_span_opt) |*h2d_span| sp.endGpu(h2d_span, sp.currentSlice());
            const h2d_bytes: u64 = @intCast(B * H * 2 + @sizeOf(DraftMeta));
            sp.noteCopyBytes(sp.currentSlice(), false, h2d_bytes);
        }

        // The graph schedules every correction. A one-lane grouped plan
        // suppresses the expensive projections from the first clip onward.
        const sp_mod = @import("dfly2_stage_prof.zig");
        const hp_sp: ?*sp_mod.Profiler = if (dr.head_prof_on) e.stage_prof else null;
        const clip_any = dr.adaptive_on or dr.clip_threshold != null or dr.cum_clip != null or dr.accept_log_path != null;
        const graph_on = dr.draft_graph and e.stage_prof == null;
        const cond_graph_on = graph_on and B == 1 and (dr.adaptive_on or dr.clip_threshold != null or dr.cum_clip != null) and dr.cu_ctx != null and blk: {
            if (std.c.getenv("TF_DFLY2_COND_GRAPH")) |v| {
                if (std.mem.eql(u8, std.mem.span(v), "0")) break :blk false;
            }
            break :blk true;
        };
        // A single lane can stop before the projection. Keep the batched and profiled paths asynchronous.
        const gate: u64 = if (graph_on and !cond_graph_on and B == 1 and dr.clip_threshold != null) dr.dev_gate else 0;
        const early = !graph_on and B == 1 and (dr.adaptive_on or dr.clip_threshold != null or dr.cum_clip != null) and e.stage_prof == null;
        const out_stride = if (early) 1 else dr.max_bs;
        const limit = if (early) c1_eff_k else cap_k;
        var conf_host: [NUM_PROPOSALS * MAX_BS]f32 = @splat(1.0);
        var projected: usize = 0;
        const gslot = &dr.draft_graphs[B - 1];
        if (graph_on and gslot.exec != null and gslot.h == emb_ptr and gslot.cond == cond_graph_on and gslot.cap_k == cap_k) {
            try gslot.exec.?.launchOn(st);
            dr.countReplay(gslot.delta);
        } else if (cond_graph_on) {
            // Blackwell conditional IF root graph: skips ALL remaining HC steps + GQA + LM head on first clip.
            const before = dr.callCounts();
            try st.synchronize();
            var root = try cuda.graph.Graph.init(d);
            defer root.deinit();
            var h_lm: [NUM_PROPOSALS]cuda.abi.GraphConditionalHandle = undefined;
            var h_step: [NUM_PROPOSALS]cuda.abi.GraphConditionalHandle = @splat(0);
            for (0..cap_k) |idx| {
                h_lm[idx] = try root.createConditionalHandle(dr.cu_ctx, 0);
                if (idx > 0) h_step[idx] = try root.createConditionalHandle(dr.cu_ctx, 0);
            }
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = st,
                .tri = tri,
                .k = &e.batch_k,
                .s = sc,
                .m = e.model(),
                .seq = undefined,
                .hooks = .{ .logits = .none },
            };

            // Stage A: Slot-0 fusion + RoPE + 5-layer trunk + HC KV prep + slot j=1 HC + conf_cond(0)
            try cuda.graph.beginCapture(st, .thread_local);
            var stage_a_cap = true;
            errdefer if (stage_a_cap) {
                if (cuda.graph.endCapture(st)) |orphan| {
                    var g = orphan;
                    g.deinit();
                } else |_| {}
            };
            {
                var ga: cuda.Args = .{};
                ga.add(dr.dev_prev_h_ptrs);
                ga.add(dr.prev_h_batch);
                try cuda.launch.launch(dr.k.gather_prev_h, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, st, &ga);
            }
            try tri.embedRows(e.table.view(), dr.dev_ids, emb_ptr, H, wt.streams, 1);
            try dr.launchRmsNorm(st, emb_ptr, wt.streams * H, dr.w.enorm, dr.slot0_cat, 2 * H, 1);
            try dr.launchRmsNorm(st, dr.prev_h_batch, H, dr.w.hnorm, dr.slot0_cat + @as(u64, H * 2), 2 * H, 1);
            try dr.launchLinear(st, dr.slot0_cat, 2 * H, dr.w.eh_proj, dr.eh_out, 1);
            {
                var a: cuda.Args = .{};
                a.add(emb_ptr);
                a.add(@as(c_longlong, @intCast(wt.streams * H)));
                a.add(dr.eh_out);
                a.add(dr.w.fusion_gate);
                a.add(dr.mask_embed);
                a.add(dr.dev_pos);
                a.add(dr.hidden);
                try cuda.launch.launch(dr.k.slot0_fuse, .{ .grid = .{ .x = 1, .y = BLOCK }, .block = .{ .x = 256 } }, st, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(dr.dev_pos);
                a.add(dr.inv_freq);
                a.add(dr.cos32);
                a.add(dr.sin32);
                try cuda.launch.launch(dr.k.rope_cos_sin, .{ .grid = .{ .x = 1, .y = BLOCK }, .block = .{ .x = HALF } }, st, &a);
            }
            try dr.launchRmsNorm(st, dr.hidden, H, dr.w.layers[0].in_norm, dr.norm_in, H, BLOCK);
            for (dr.w.layers, 0..) |lw, li| {
                try dr.launchLinear(st, dr.norm_in, H, lw.qkv, dr.qkv_out, BLOCK);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.qkv_out);
                    a.add(lw.q_norm);
                    a.add(lw.k_norm);
                    a.add(dr.cos32);
                    a.add(dr.sin32);
                    a.add(dr.q8);
                    a.add(dr.gate8);
                    a.add(dr.kloc8);
                    a.add(dr.vloc8);
                    a.add(dr.config.rms_norm_eps);
                    try cuda.launch.launch(dr.k.qkv_norm_rope_split, .{ .grid = .{ .x = BLOCK, .y = NQ + 2 * NKV }, .block = .{ .x = HD } }, st, &a);
                }
                try dr.launchGqa(st, li, dr.q8, dr.kloc8, dr.vloc8, dr.attn8, 1, BLOCK, BLOCK, BLOCK);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.attn8);
                    a.add(dr.gate8);
                    a.add(dr.o_in8);
                    try cuda.launch.launch(dr.k.attn_gate, .{ .grid = .{ .x = BLOCK, .y = NQ }, .block = .{ .x = HD } }, st, &a);
                }
                try dr.launchLinear(st, dr.o_in8, NQ * HD, lw.o, dr.norm_in, BLOCK);
                try dr.launchAddRmsNorm(st, dr.hidden, dr.norm_in, lw.post_norm, dr.norm_in, BLOCK);
                try dr.launchLinear(st, dr.norm_in, H, lw.gate_up, dr.gu_out, BLOCK);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.gu_out);
                    a.add(dr.mlp_mid);
                    a.add(@as(c_int, @intCast(INTER)));
                    try cuda.launch.launch(dr.k.swiglu, .{ .grid = .{ .x = BLOCK, .y = (INTER + 255) / 256 }, .block = .{ .x = 256 } }, st, &a);
                }
                try dr.launchLinear(st, dr.mlp_mid, INTER, lw.down, dr.norm_in, BLOCK);
                const next_norm = if (li + 1 < dr.w.layers.len) dr.w.layers[li + 1].in_norm else dr.w.final_norm;
                const next_out = if (li + 1 < dr.w.layers.len) dr.norm_in else dr.hidden_pre;
                try dr.launchAddRmsNorm(st, dr.hidden, dr.norm_in, next_norm, next_out, BLOCK);
            }
            try dr.launchRmsNorm(st, dr.hidden_pre, H, dr.w.hc.hidden_norm, dr.h_norm, H, BLOCK);
            try dr.launchLinear(st, dr.h_norm, H, dr.w.hc.kv, dr.hc_kv_raw, BLOCK);
            {
                var a: cuda.Args = .{};
                a.add(dr.hc_kv_raw);
                a.add(dr.w.hc.k_norm);
                a.add(dr.cos32);
                a.add(dr.sin32);
                a.add(dr.hc_kloc);
                a.add(dr.hc_vloc);
                a.add(dr.config.rms_norm_eps);
                try cuda.launch.launch(dr.k.hc_kv_norm_rope, .{ .grid = .{ .x = BLOCK, .y = 2 * NKV }, .block = .{ .x = HD } }, st, &a);
            }
            // Emit HC[j=1]
            try dr.emitHcStepCond(tri, e.table.view(), emb_ptr, st, 1, dr.dev_ids, out_stride, h_lm[0], if (cap_k > 1) h_step[1] else 0, cap_k > 1);
            stage_a_cap = false;
            var stage_a = try cuda.graph.endCapture(st);
            defer stage_a.deinit();
            var prev_node = try root.addChildGraph(&.{}, stage_a);

            // Stage B: Conditional IF nodes for LM[0], HC[1], LM[1], ..., HC[cap_k-1], LM[cap_k-1]
            for (1..cap_k + 1) |j| {
                const slot = j - 1;
                if (j > 1) {
                    const prev_tok_slot = dr.dev_tok_out + @as(u64, (slot - 1) * out_stride * 4);
                    const hc_if = try root.addConditionalIf(&.{prev_node}, h_step[slot], dr.cu_ctx);
                    try cuda.graph.beginCaptureToGraph(st, hc_if.body, .thread_local);
                    try dr.emitHcStepCond(
                        tri,
                        e.table.view(),
                        emb_ptr,
                        st,
                        j,
                        prev_tok_slot,
                        out_stride,
                        h_lm[slot],
                        if (j < cap_k) h_step[slot + 1] else 0,
                        j < cap_k,
                    );
                    _ = try cuda.graph.endCapture(st);
                    prev_node = hc_if.node;
                }
                const tok_slot = dr.dev_tok_out + @as(u64, slot * out_stride * 4);
                const lm_if = try root.addConditionalIf(&.{prev_node}, h_lm[slot], dr.cu_ctx);
                try cuda.graph.beginCaptureToGraph(st, lm_if.body, .thread_local);
                try dr.launchDraftLmHead(&p, st, tok_slot, 1, 0, null);
                _ = try cuda.graph.endCapture(st);
                prev_node = lm_if.node;
            }

            var exec = try root.instantiate();
            errdefer exec.deinit();
            const after = dr.callCounts();
            var delta: [7]u64 = undefined;
            for (&delta, after, before) |*d_i, next, prev| d_i.* = next - prev;
            if (delta[6] != cap_k) return error.InvalidDraftGraph;
            try exec.launchOn(st);
            if (gslot.exec) |*old| old.deinit();
            gslot.* = .{ .exec = exec, .h = emb_ptr, .cond = true, .cap_k = cap_k, .delta = delta };
            dr.graph_captures += 1;
            std.log.info("dfly2-qsa: captured Blackwell conditional IF draft graph (B=1, cap_k={d}, adaptive={}, clip={d:.3}, cum_clip={d:.3}, screen={})", .{
                cap_k,
                dr.adaptive_on,
                dr.clip_threshold orelse 0.0,
                c1_dec.cum_clip,
                if (dr.int4_head) |h| h.screen_buf != null else false,
            });
        } else {
            const before = dr.callCounts();
            if (graph_on) try cuda.graph.beginCapture(st, .thread_local);
            var capturing = graph_on;
            errdefer if (capturing) {
                if (cuda.graph.endCapture(st)) |orphan| {
                    var g = orphan;
                    g.deinit();
                } else |_| {}
            };
            // 2. Slot-0 anchor fusion (`anchor_e + (a>0)*gate*eh_proj([enorm(e), hnorm(prev_h)])`) + mask broadcast.
            var trunk_span_opt: ?@import("dfly2_stage_prof.zig").GpuSpan = null;
            if (e.stage_prof) |sp| trunk_span_opt = sp.beginGpu(.draft_trunk, st, .main);
            {
                var ga: cuda.Args = .{};
                ga.add(dr.dev_prev_h_ptrs);
                ga.add(dr.prev_h_batch);
                try cuda.launch.launch(dr.k.gather_prev_h, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &ga);
            }
            try tri.embedRows(e.table.view(), dr.dev_ids, emb_ptr, H, wt.streams, B);
            try dr.launchRmsNorm(st, emb_ptr, wt.streams * H, dr.w.enorm, dr.slot0_cat, 2 * H, B);
            try dr.launchRmsNorm(st, dr.prev_h_batch, H, dr.w.hnorm, dr.slot0_cat + @as(u64, H * 2), 2 * H, B);
            try dr.launchLinear(st, dr.slot0_cat, 2 * H, dr.w.eh_proj, dr.eh_out, B);
            {
                var a: cuda.Args = .{};
                a.add(emb_ptr);
                a.add(@as(c_longlong, @intCast(wt.streams * H)));
                a.add(dr.eh_out);
                a.add(dr.w.fusion_gate);
                a.add(dr.mask_embed);
                a.add(dr.dev_pos);
                a.add(dr.hidden);
                try cuda.launch.launch(dr.k.slot0_fuse, .{ .grid = .{ .x = @intCast(B), .y = BLOCK }, .block = .{ .x = 256 } }, st, &a);
            }

            // 3. Partial RoPE cos/sin [B, 8, 32] for positions `anchor_pos + 0..7`.
            {
                var a: cuda.Args = .{};
                a.add(dr.dev_pos);
                a.add(dr.inv_freq);
                a.add(dr.cos32);
                a.add(dr.sin32);
                try cuda.launch.launch(dr.k.rope_cos_sin, .{ .grid = .{ .x = @intCast(B), .y = BLOCK }, .block = .{ .x = HALF } }, st, &a);
            }

            // 4. 5-layer bidirectional DFly2-QSA trunk reading target upper-five QSA KV (`ai = 5..9`) read-only.
            const total_rows = B * BLOCK;
            try dr.launchRmsNorm(st, dr.hidden, H, dr.w.layers[0].in_norm, dr.norm_in, H, total_rows);
            for (dr.w.layers, 0..) |lw, li| {
                try dr.launchLinear(st, dr.norm_in, H, lw.qkv, dr.qkv_out, total_rows);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.qkv_out);
                    a.add(lw.q_norm);
                    a.add(lw.k_norm);
                    a.add(dr.cos32);
                    a.add(dr.sin32);
                    a.add(dr.q8);
                    a.add(dr.gate8);
                    a.add(dr.kloc8);
                    a.add(dr.vloc8);
                    a.add(dr.config.rms_norm_eps);
                    try cuda.launch.launch(
                        dr.k.qkv_norm_rope_split,
                        .{ .grid = .{ .x = @intCast(total_rows), .y = NQ + 2 * NKV }, .block = .{ .x = HD } },
                        st,
                        &a,
                    );
                }
                // Bidirectional GQA: `s_q = 8, s_loc_active = 8`, zero writes to target KV!
                try dr.launchGqa(st, li, dr.q8, dr.kloc8, dr.vloc8, dr.attn8, B, BLOCK, BLOCK, BLOCK);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.attn8);
                    a.add(dr.gate8);
                    a.add(dr.o_in8);
                    try cuda.launch.launch(dr.k.attn_gate, .{ .grid = .{ .x = @intCast(total_rows), .y = NQ }, .block = .{ .x = HD } }, st, &a);
                }
                try dr.launchLinear(st, dr.o_in8, NQ * HD, lw.o, dr.norm_in, total_rows);
                try dr.launchAddRmsNorm(st, dr.hidden, dr.norm_in, lw.post_norm, dr.norm_in, total_rows);
                try dr.launchLinear(st, dr.norm_in, H, lw.gate_up, dr.gu_out, total_rows);
                {
                    var a: cuda.Args = .{};
                    a.add(dr.gu_out);
                    a.add(dr.mlp_mid);
                    a.add(@as(c_int, @intCast(INTER)));
                    try cuda.launch.launch(dr.k.swiglu, .{ .grid = .{ .x = @intCast(total_rows), .y = (INTER + 255) / 256 }, .block = .{ .x = 256 } }, st, &a);
                }
                try dr.launchLinear(st, dr.mlp_mid, INTER, lw.down, dr.norm_in, total_rows);
                const next_norm = if (li + 1 < dr.w.layers.len) dr.w.layers[li + 1].in_norm else dr.w.final_norm;
                const next_out = if (li + 1 < dr.w.layers.len) dr.norm_in else dr.hidden_pre;
                try dr.launchAddRmsNorm(st, dr.hidden, dr.norm_in, next_norm, next_out, total_rows);
            }

            // 5. HiddenStatesCorrectionQSA precompute over all `B * 8` slots (h_norm, BF16 w_h, local KV).
            try dr.launchRmsNorm(st, dr.hidden_pre, H, dr.w.hc.hidden_norm, dr.h_norm, H, total_rows);
            if (dr.w.hc.w_h) |wh| {
                if (dr.w.fitq != null) return error.DFly2QSADispatchMismatch;
                try mm.matmul(&dr.k.mk, st, dr.h_norm, H, wh, dr.h_proj_all, dr.mm_part, total_rows, false);
                dr.bf16_linear_calls += 1;
            }
            try dr.launchLinear(st, dr.h_norm, H, dr.w.hc.kv, dr.hc_kv_raw, total_rows);
            {
                var a: cuda.Args = .{};
                a.add(dr.hc_kv_raw);
                a.add(dr.w.hc.k_norm);
                a.add(dr.cos32);
                a.add(dr.sin32);
                a.add(dr.hc_kloc);
                a.add(dr.hc_vloc);
                a.add(dr.config.rms_norm_eps);
                try cuda.launch.launch(
                    dr.k.hc_kv_norm_rope,
                    .{ .grid = .{ .x = @intCast(total_rows), .y = 2 * NKV }, .block = .{ .x = HD } },
                    st,
                    &a,
                );
            }
            if (e.stage_prof) |sp| {
                if (trunk_span_opt) |*trunk_span| sp.endGpu(trunk_span, sp.currentSlice());
            }

            // 6. Causal 7-step autoregressive HiddenStatesCorrectionQSA + frozen target lm_head argmax (+ optional D0c).
            var heads_span_opt: ?sp_mod.GpuSpan = null;
            if (e.stage_prof) |sp| heads_span_opt = sp.beginGpu(.draft_heads, st, .main);
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = st,
                .tri = tri,
                .k = &e.batch_k,
                .s = sc,
                .m = e.model(),
                .seq = undefined,
                .hooks = .{ .logits = .none },
            };
            var prev_ids_dev = dr.dev_ids; // step j=1 uses anchor_tokens (already in dr.dev_ids!)
            if (early) dr.prehead_batches += 1;
            for (1..limit + 1) |j| {
                {
                    var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_embed_norm, st) else null;
                    defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                    try tri.embedRows(e.table.view(), prev_ids_dev, emb_ptr, H, wt.streams, B);
                    try dr.launchRmsNorm(st, emb_ptr, wt.streams * H, dr.w.hc.embed_norm, dr.e_norm, H, B);
                }
                if (dr.w.hc.w_e) |we| {
                    if (dr.w.fitq != null) return error.DFly2QSADispatchMismatch;
                    var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_guq_gemv, st) else null;
                    defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                    try mm.matmul(&dr.k.mk, st, dr.e_norm, H, we, dr.e_proj, dr.mm_part, B, false);
                    dr.bf16_linear_calls += 1;
                } else {
                    if (dr.w.fitq == null) return error.DFly2QSADispatchMismatch;
                    if (dr.hc_guq_fused) |*fused| {
                        const fs = dr.w.fitq orelse return error.DFly2QSAFitqMissing;
                        if (hp_sp) |sp| {
                            try fused.runObserved(st, fs.kernels(), dr.h_norm, dr.e_norm, j, @intCast(B), LinearHeadObs{ .sp = sp, .prod = .hc_guq_produce, .gemv = .hc_guq_gemv });
                        } else {
                            try fused.run(st, fs.kernels(), dr.h_norm, dr.e_norm, j, @intCast(B));
                        }
                        dr.fitq_linear_calls += 1;
                        dr.hc_guq_fused_calls += 1;
                    } else {
                        // Default FITQ mode: concatenate `[h_norm[b, j], e_norm[b]]` into idle `slot0_cat` [B, 4096]
                        // and run the full unsplit K=4096 FITQ matrix (`h_proj_all` stays zeroed from load).
                        {
                            var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_concat_copy, st) else null;
                            defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                            for (0..B) |bi| {
                                const dst_row = dr.slot0_cat + @as(u64, bi * 2 * H * 2);
                                const h_src = dr.h_norm + @as(u64, (bi * BLOCK + j) * H * 2);
                                const e_src = dr.e_norm + @as(u64, bi * H * 2);
                                try copyAsync(st, dst_row, h_src, H * 2);
                                try copyAsync(st, dst_row + @as(u64, H * 2), e_src, H * 2);
                            }
                        }
                        if (hp_sp) |sp| {
                            try dr.launchLinearObserved(st, dr.slot0_cat, 2 * H, .{ .fitq = dr.w.hc.guq.? }, dr.e_proj, B, sp, .hc_guq_produce, .hc_guq_gemv);
                        } else {
                            try dr.launchLinear(st, dr.slot0_cat, 2 * H, .{ .fitq = dr.w.hc.guq.? }, dr.e_proj, B);
                        }
                        dr.hc_guq_default_calls += 1;
                    }
                }
                {
                    var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_swiglu_qnorm, st) else null;
                    defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                    var a: cuda.Args = .{};
                    a.add(dr.e_proj);
                    a.add(dr.h_proj_all);
                    a.add(dr.w.hc.q_norm);
                    a.add(dr.cos32);
                    a.add(dr.sin32);
                    a.add(dr.hc_swi);
                    a.add(dr.hc_q1);
                    a.add(@as(c_int, @intCast(j)));
                    a.add(@as(c_int, @intCast(HC_INTER)));
                    a.add(dr.config.rms_norm_eps);
                    try cuda.launch.launch(
                        dr.k.hc_add_swiglu_qnorm_rope,
                        .{ .grid = .{ .x = @intCast(B), .y = NQ + (HC_INTER + 255) / 256 }, .block = .{ .x = HD } },
                        st,
                        &a,
                    );
                }
                if (hp_sp) |sp| {
                    try dr.launchLinearObserved(st, dr.hc_swi, HC_INTER, dr.w.hc.down, dr.hc_down, B, sp, .hc_down_produce, .hc_down_gemv);
                    var sub_opt: ?sp_mod.HeadSubSpan = sp.beginHeadSubGpu(.hc_gqa, st);
                    defer if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                    try dr.launchGqa(st, 4, dr.hc_q1, dr.hc_kloc, dr.hc_vloc, dr.hc_attn_out, B, 1, j + 1, BLOCK);
                } else if (dr.hc_fork_on) {
                    // Parallel fork-join DAG: hc.down (uses fitq kit.x) || hc_gqa (uses split_po/pm/pl) share zero buffers.
                    try dr.hc_fork_ev.record(st);
                    try dr.hc_stream.wait(dr.hc_fork_ev);
                    try dr.launchLinear(dr.hc_stream, dr.hc_swi, HC_INTER, dr.w.hc.down, dr.hc_down, B);
                    try dr.hc_join_ev.record(dr.hc_stream);
                    try dr.launchGqa(st, 4, dr.hc_q1, dr.hc_kloc, dr.hc_vloc, dr.hc_attn_out, B, 1, j + 1, BLOCK);
                    try st.wait(dr.hc_join_ev);
                } else {
                    try dr.launchLinear(st, dr.hc_swi, HC_INTER, dr.w.hc.down, dr.hc_down, B);
                    try dr.launchGqa(st, 4, dr.hc_q1, dr.hc_kloc, dr.hc_vloc, dr.hc_attn_out, B, 1, j + 1, BLOCK);
                }
                if (hp_sp) |sp| {
                    try dr.launchLinearObserved(st, dr.hc_attn_out, NQ * HD, dr.w.hc.o, dr.hc_o_out, B, sp, .hc_o_produce, .hc_o_gemv);
                } else {
                    try dr.launchLinear(st, dr.hc_attn_out, NQ * HD, dr.w.hc.o, dr.hc_o_out, B);
                }
                {
                    var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_add3_conf, st) else null;
                    defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                    if (clip_any and gate == 0) {
                        var fa: cuda.Args = .{};
                        fa.add(dr.hidden_pre);
                        fa.add(dr.hc_down);
                        fa.add(dr.hc_o_out);
                        fa.add(dr.hc_h);
                        fa.add(@as(c_int, @intCast(j)));
                        fa.add(dr.w.conf_w);
                        fa.add(dr.w.conf_b);
                        fa.add(dr.dev_conf_out + @as(u64, (j - 1) * out_stride * 4));
                        try cuda.launch.launch(dr.k.hc_add3_conf_sigmoid, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &fa);
                    } else {
                        var a: cuda.Args = .{};
                        a.add(dr.hidden_pre);
                        a.add(dr.hc_down);
                        a.add(dr.hc_o_out);
                        a.add(dr.hc_h);
                        a.add(@as(c_int, @intCast(j)));
                        try cuda.launch.launch(dr.k.hc_add3, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &a);
                        // Optional D0c confidence probability (only launched when explicitly enabled via TF_DFLY2_CONF_CLIP).
                        if (clip_any) {
                            var ca: cuda.Args = .{};
                            ca.add(dr.hc_h);
                            ca.add(dr.w.conf_w);
                            ca.add(dr.w.conf_b);
                            ca.add(dr.dev_conf_out + @as(u64, (j - 1) * out_stride * 4));
                            ca.add(gate);
                            ca.add(@as(c_int, @intFromBool(j == 1)));
                            ca.add(@as(f32, dr.clip_threshold orelse 0.0));
                            try cuda.launch.launch(dr.k.conf_sigmoid, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &ca);
                        }
                    }
                }
                if (early) {
                    const slot = j - 1;
                    try st.synchronize();
                    try cuda.memory.download(d, dr.dev_conf_out + @as(u64, slot * 4), std.mem.asBytes(&conf_host[slot]));
                    dr.prehead_checks += 1;
                    const early_cc: ?f32 = if (dr.adaptive_on) c1_dec.cum_clip else dr.cum_clip;
                    if (cap_mod.decideD0cProposalsCorr(conf_host[0 .. slot + 1], slot + 1, dr.clip_threshold, early_cc, c1_dec.surv_alpha).clipped) break;
                }
                // Draft projection only. The verifier always uses the original target head.
                const tok_slot = dr.dev_tok_out + @as(u64, (j - 1) * out_stride * 4);
                try dr.launchDraftLmHead(&p, st, tok_slot, B, gate, hp_sp);
                prev_ids_dev = tok_slot;
                projected += 1;
            }
            if (early) dr.prehead_projections += projected;
            if (e.stage_prof) |sp| {
                if (heads_span_opt) |*heads_span| sp.endGpu(heads_span, sp.currentSlice());
            }

            if (graph_on) {
                capturing = false;
                var graph = try cuda.graph.endCapture(st);
                defer graph.deinit();
                var exec = try graph.instantiate();
                errdefer exec.deinit();
                const after = dr.callCounts();
                var delta: [7]u64 = undefined;
                for (&delta, after, before) |*d_i, next, prev| d_i.* = next - prev;
                if (delta[6] != cap_k) return error.InvalidDraftGraph;
                try exec.launchOn(st);
                if (gslot.exec) |*old| old.deinit();
                gslot.* = .{ .exec = exec, .h = emb_ptr, .cond = false, .cap_k = cap_k, .delta = delta };
                dr.graph_captures += 1;
            }
        }

        // 7. Collect only produced slots. Enqueue async pinned D2H BEFORE synchronize on hot paths!
        var tok_host: [NUM_PROPOSALS * MAX_BS]u32 = @splat(0);
        if (e.stage_prof) |sp| {
            const sync_t0 = @import("cuda_fitq_pipe.zig").nowNs();
            try st.synchronize();
            const sync_dt = @import("cuda_fitq_pipe.zig").nowNs() -| sync_t0;
            sp.recordHostOnly(.host_sync, sp.currentSlice(), sync_dt, false);
            if (hp_sp) |hsp| hsp.resolvePendingHeadSubStages(hsp.currentSlice());
            const d2h_t0 = @import("cuda_fitq_pipe.zig").nowNs();
            try cuda.memory.download(d, dr.dev_tok_out, std.mem.sliceAsBytes(tok_host[0 .. NUM_PROPOSALS * dr.max_bs]));
            var d2h_bytes: u64 = @intCast(NUM_PROPOSALS * dr.max_bs * @sizeOf(u32));
            if (clip_any) {
                try cuda.memory.download(d, dr.dev_conf_out, std.mem.sliceAsBytes(conf_host[0 .. NUM_PROPOSALS * dr.max_bs]));
                d2h_bytes += @intCast(NUM_PROPOSALS * dr.max_bs * @sizeOf(f32));
            }
            const d2h_dt = @import("cuda_fitq_pipe.zig").nowNs() -| d2h_t0;
            sp.recordHostOnly(.copies_d2h, sp.currentSlice(), d2h_dt, false);
            sp.noteCopyBytes(sp.currentSlice(), true, d2h_bytes);
        } else if (early) {
            try st.synchronize();
            if (projected != 0) {
                try cuda.memory.download(d, dr.dev_tok_out, std.mem.sliceAsBytes(tok_host[0..projected]));
            }
        } else {
            const d2h_bytes: usize = if (clip_any) @sizeOf(DraftOut) else @sizeOf([NUM_PROPOSALS * MAX_BS]u32);
            try d.check(d.api.cuMemcpyDtoHAsync_v2(dr.host_out.bytes.ptr, dr.out_buf.ptr, d2h_bytes, st.handle), "cuMemcpyDtoHAsync");
            try st.synchronize();
            const hout: *const DraftOut = @ptrCast(@alignCast(dr.host_out.bytes.ptr));
            tok_host = hout.tok;
            if (clip_any) conf_host = hout.conf;
        }

        for (reqs, 0..) |q, bi| {
            var res: DraftResult = .{};
            var probs_b: [NUM_PROPOSALS]f32 = @splat(1.0);
            for (0..NUM_PROPOSALS) |k_idx| {
                res.tokens[k_idx] = tok_host[k_idx * out_stride + bi];
                probs_b[k_idx] = conf_host[k_idx * out_stride + bi];
                res.probs[k_idx] = probs_b[k_idx];
            }
            if (gate != 0) {
                var computed: u32 = 0;
                try cuda.memory.download(d, gate + 20, std.mem.asBytes(&computed));
                const expected = cap_mod.decideD0cProposals(&probs_b, NUM_PROPOSALS, dr.clip_threshold);
                if (computed != expected.count) return error.DFly2QSAClipMismatch;
                for (res.tokens[computed..]) |id| if (id != 0) return error.DFly2QSAClipMismatch;
                dr.graph_projections += computed;
                dr.graph_gated_batches += 1;
            }
            const dec_q: cfg_mod.AdaptiveDecision = if (dr.adaptive_on)
                dr.adaptive.decide(B, q.anchor_pos, q.slot.tau_ema)
            else
                .{ .cum_clip = dr.cum_clip orelse 0.0, .max_k = cap_k, .surv_alpha = dr.surv_alpha_env };
            const eff_cc: ?f32 = if (dr.adaptive_on) dec_q.cum_clip else dr.cum_clip;
            const eff_k: usize = if (dr.adaptive_on)
                @min(@min(q.max_k, NUM_PROPOSALS), @min(dec_q.max_k, cap_k))
            else
                @min(@min(q.max_k, NUM_PROPOSALS), cap_k);
            const dec = cap_mod.decideD0cProposalsCorr(&probs_b, eff_k, dr.clip_threshold, eff_cc, dec_q.surv_alpha);
            if (cond_graph_on) {
                dr.graph_projections += dec.count;
                dr.graph_gated_batches += 1;
            }
            if (early and dec.count != projected) return error.DFly2QSAClipMismatch;
            res.count = dec.count;
            res.clipped = dec.clipped;
            outs[bi] = res;
        }
        dr.draft_batches += 1;
        if (dr.draft_batches == 1) {
            std.log.info(
                "dfly2-qsa: first draft batch executed (weight_path={s}, linear_code={s}, linear_dispatch={s}, gqa_kernel_path={s}, kv8={}, bf16_linear_calls={d}, fitq_linear_calls={d}, gqa_control_calls={d}, gqa_split_calls={d}, hc_guq_fused_active={}, hc_guq_fused_calls={d}, hc_guq_default_calls={d})",
                .{
                    dr.weightPathName(),
                    dr.linearCodeName(),
                    dr.linearDispatchName(),
                    dr.gqaKernelPath(),
                    dr.kv8,
                    dr.bf16_linear_calls,
                    dr.fitq_linear_calls,
                    dr.gqa_control_calls,
                    dr.gqa_split_calls,
                    dr.hc_guq_fused != null,
                    dr.hc_guq_fused_calls,
                    dr.hc_guq_default_calls,
                },
            );
        }
    }

    fn emitHcStepCond(
        dr: *Drafter,
        tri: anytype,
        embed_view: anytype,
        sc_h: u64,
        st: cuda.Stream,
        j: usize,
        prev_ids_dev: u64,
        out_stride: usize,
        lm_handle: cuda.abi.GraphConditionalHandle,
        next_step_handle: cuda.abi.GraphConditionalHandle,
        has_next: bool,
    ) !void {
        try tri.embedRows(embed_view, prev_ids_dev, sc_h, H, wt.streams, 1);
        try dr.launchRmsNorm(st, sc_h, wt.streams * H, dr.w.hc.embed_norm, dr.e_norm, H, 1);
        if (dr.hc_guq_fused) |*fused| {
            const fs = dr.w.fitq orelse return error.DFly2QSAFitqMissing;
            try fused.run(st, fs.kernels(), dr.h_norm, dr.e_norm, j, 1);
            dr.fitq_linear_calls += 1;
            dr.hc_guq_fused_calls += 1;
        } else {
            const h_src = dr.h_norm + @as(u64, j * H * 2);
            try copyAsync(st, dr.slot0_cat, h_src, H * 2);
            try copyAsync(st, dr.slot0_cat + @as(u64, H * 2), dr.e_norm, H * 2);
            try dr.launchLinear(st, dr.slot0_cat, 2 * H, .{ .fitq = dr.w.hc.guq.? }, dr.e_proj, 1);
            dr.hc_guq_default_calls += 1;
        }
        {
            var a: cuda.Args = .{};
            a.add(dr.e_proj);
            a.add(dr.h_proj_all);
            a.add(dr.w.hc.q_norm);
            a.add(dr.cos32);
            a.add(dr.sin32);
            a.add(dr.hc_swi);
            a.add(dr.hc_q1);
            a.add(@as(c_int, @intCast(j)));
            a.add(@as(c_int, @intCast(HC_INTER)));
            a.add(dr.config.rms_norm_eps);
            try cuda.launch.launch(dr.k.hc_add_swiglu_qnorm_rope, .{ .grid = .{ .x = 1, .y = NQ + (HC_INTER + 255) / 256 }, .block = .{ .x = HD } }, st, &a);
        }
        if (dr.hc_fork_on) {
            try dr.hc_fork_ev.record(st);
            try dr.hc_stream.wait(dr.hc_fork_ev);
            try dr.launchLinear(dr.hc_stream, dr.hc_swi, HC_INTER, dr.w.hc.down, dr.hc_down, 1);
            try dr.hc_join_ev.record(dr.hc_stream);
            try dr.launchGqa(st, 4, dr.hc_q1, dr.hc_kloc, dr.hc_vloc, dr.hc_attn_out, 1, 1, j + 1, BLOCK);
            try st.wait(dr.hc_join_ev);
        } else {
            try dr.launchLinear(st, dr.hc_swi, HC_INTER, dr.w.hc.down, dr.hc_down, 1);
            try dr.launchGqa(st, 4, dr.hc_q1, dr.hc_kloc, dr.hc_vloc, dr.hc_attn_out, 1, 1, j + 1, BLOCK);
        }
        try dr.launchLinear(st, dr.hc_attn_out, NQ * HD, dr.w.hc.o, dr.hc_o_out, 1);
        {
            var ca: cuda.Args = .{};
            ca.add(dr.hidden_pre);
            ca.add(dr.hc_down);
            ca.add(dr.hc_o_out);
            ca.add(dr.hc_h);
            ca.add(@as(c_int, @intCast(j)));
            ca.add(dr.w.conf_w);
            ca.add(dr.w.conf_b);
            ca.add(dr.dev_conf_out);
            ca.add(@as(c_int, @intCast(out_stride)));
            ca.add(@as(c_int, @intCast(j - 1)));
            ca.add(@as(f32, dr.clip_threshold orelse 0.0));
            ca.add(dr.dev_cum_clip);
            ca.add(dr.dev_max_k);
            ca.add(dr.dev_surv_alpha);
            ca.add(lm_handle);
            ca.add(next_step_handle);
            ca.add(@as(c_int, @intFromBool(has_next)));
            try cuda.launch.launch(dr.k.hc_add3_conf_cond, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, st, &ca);
        }
    }

    fn launchDraftLmHead(
        dr: *Drafter,
        p: anytype,
        st: cuda.Stream,
        tok_slot: u64,
        B: usize,
        gate: u64,
        hp_sp: ?*@import("dfly2_stage_prof.zig").Profiler,
    ) !void {
        const sp_mod = @import("dfly2_stage_prof.zig");
        if (dr.int4_head) |*h| {
            if (h.screen_buf != null and gate == 0) {
                var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_lm_head, st) else null;
                defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
                {
                    var qa: cuda.Args = .{};
                    qa.add(dr.hc_h);
                    qa.add(h.screen_x81);
                    try cuda.launch.launch(dr.k.quantize_q8_1_bf16, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &qa);
                }
                if (B == 1) {
                    const score_fn = if (h.screen_cache_l2) dr.k.int4_screen_score_b1_l2 else dr.k.int4_screen_score_b1_cs;
                    var sa: cuda.Args = .{};
                    sa.add(h.screen_wq);
                    sa.add(h.screen_sc);
                    sa.add(h.screen_x81);
                    sa.add(@as(c_int, @intCast(h.screen_rows)));
                    sa.add(@as(c_int, @intCast(h.screen_tiles)));
                    sa.add(h.screen_cand);
                    try cuda.launch.launch(score_fn, .{ .grid = .{ .x = @intCast(h.screen_tiles) }, .block = .{ .x = 128 } }, st, &sa);
                } else {
                    const score_fn = if (B <= 4)
                        (if (h.screen_cache_l2) dr.k.int4_screen_score_b4_l2 else dr.k.int4_screen_score_b4_cs)
                    else if (B <= 8)
                        (if (h.screen_cache_l2) dr.k.int4_screen_score_b8_l2 else dr.k.int4_screen_score_b8_cs)
                    else
                        (if (h.screen_cache_l2) dr.k.int4_screen_score_b16_l2 else dr.k.int4_screen_score_b16_cs);
                    var sa: cuda.Args = .{};
                    sa.add(h.screen_wq);
                    sa.add(h.screen_sc);
                    sa.add(h.screen_x81);
                    sa.add(@as(c_int, @intCast(B)));
                    sa.add(@as(c_int, @intCast(h.screen_rows)));
                    sa.add(@as(c_int, @intCast(h.screen_tiles)));
                    sa.add(h.screen_cand);
                    const is_2tile = B <= 8;
                    const grid_x: u32 = @intCast(if (is_2tile) (h.screen_tiles + 1) / 2 else h.screen_tiles);
                    const block_x: u32 = if (is_2tile) 256 else 128;
                    try cuda.launch.launch(score_fn, .{ .grid = .{ .x = grid_x }, .block = .{ .x = block_x } }, st, &sa);
                }
                {
                    var fa: cuda.Args = .{};
                    fa.add(h.buf.ptr);
                    fa.add(h.buf.ptr + h.rows * (H / 2));
                    fa.add(dr.hc_h);
                    fa.add(@as(c_int, @intCast(h.screen_tiles)));
                    fa.add(h.screen_cand);
                    fa.add(dr.dev_extra_rows);
                    fa.add(dr.dev_extra_cnt);
                    fa.add(tok_slot);
                    try cuda.launch.launch(dr.k.int4_screen_final, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 512 } }, st, &fa);
                }
                h.calls += 1;
                return;
            }
        }
        const logits_ptr = blk: {
            var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_lm_head, st) else null;
            defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
            if (dr.int4_head) |*h| {
                const eff_rows = h.screen_rows;
                try cuda.int4.draftDense(&h.k, st, dr.hc_h, H, .{
                    .w = h.buf.ptr,
                    .s = h.buf.ptr + h.rows * (H / 2),
                    .n = @intCast(eff_rows),
                    .k = H,
                }, dr.draft_logits, B, gate);
                h.calls += 1;
                break :blk dr.draft_logits;
            }
            break :blk try projectTargetHead(p, dr.hc_h, dr.draft_logits, B);
        };
        {
            var sub_opt: ?sp_mod.HeadSubSpan = if (hp_sp) |sp| sp.beginHeadSubGpu(.hc_argmax, st) else null;
            defer if (hp_sp) |sp| if (sub_opt) |*sub| sp.endHeadSubGpu(sub, sp.currentSlice());
            var a: cuda.Args = .{};
            a.add(logits_ptr);
            a.add(tok_slot);
            a.add(@as(c_int, @intCast(if (dr.int4_head) |h| h.screen_rows else VOCAB)));
            a.add(@as(u64, if (dr.int4_head) |h| h.id_map else 0));
            a.add(gate);
            try cuda.launch.launch(dr.k.argmax_vocab, .{ .grid = .{ .x = @intCast(B) }, .block = .{ .x = 256 } }, st, &a);
        }
    }

    fn launchLinear(dr: *Drafter, st: cuda.Stream, in: u64, ldi: usize, w: load_mod.Lin, out: u64, rows: usize) !void {
        switch (w) {
            .bf16 => |t| {
                if (dr.w.fitq != null) return error.DFly2QSADispatchMismatch;
                try mm.matmul(&dr.k.mk, st, in, ldi, t, out, dr.mm_part, rows, false);
                dr.bf16_linear_calls += 1;
            },
            .fitq => |f| {
                if (dr.w.fitq == null) return error.DFly2QSADispatchMismatch;
                if (ldi != f.k) return error.DFly2QSABadTensorShape;
                if (rows == 0) return;
                const fs = dr.w.fitq orelse return error.DFly2QSAFitqMissing;
                const kit = if (fs.kit) |*k| k else return error.DFly2QSAFitqMissing;
                const tab = try kit.table(f.ms[0].m.w, out);
                try kit.run(st, fs.kernels(), tab, in, @intCast(rows));
                dr.fitq_linear_calls += 1;
            },
        }
    }

    const LinearHeadObs = struct {
        sp: *@import("dfly2_stage_prof.zig").Profiler,
        prod: @import("dfly2_stage_prof.zig").HeadSubStage,
        gemv: @import("dfly2_stage_prof.zig").HeadSubStage,

        pub fn beforeProduce(self: LinearHeadObs, st: cuda.Stream) @import("dfly2_stage_prof.zig").HeadSubSpan {
            return self.sp.beginHeadSubGpu(self.prod, st);
        }
        pub fn afterProduce(self: LinearHeadObs, span: *@import("dfly2_stage_prof.zig").HeadSubSpan) void {
            self.sp.endHeadSubGpu(span, self.sp.currentSlice());
        }
        pub fn beforeExec(self: LinearHeadObs, st: cuda.Stream) @import("dfly2_stage_prof.zig").HeadSubSpan {
            return self.sp.beginHeadSubGpu(self.gemv, st);
        }
        pub fn afterExec(self: LinearHeadObs, span: *@import("dfly2_stage_prof.zig").HeadSubSpan) void {
            self.sp.endHeadSubGpu(span, self.sp.currentSlice());
        }
    };

    fn launchLinearObserved(
        dr: *Drafter,
        st: cuda.Stream,
        in: u64,
        ldi: usize,
        w: load_mod.Lin,
        out: u64,
        rows: usize,
        sp: *@import("dfly2_stage_prof.zig").Profiler,
        prod_sub: @import("dfly2_stage_prof.zig").HeadSubStage,
        gemv_sub: @import("dfly2_stage_prof.zig").HeadSubStage,
    ) !void {
        switch (w) {
            .bf16 => |t| {
                if (dr.w.fitq != null) return error.DFly2QSADispatchMismatch;
                var span = sp.beginHeadSubGpu(gemv_sub, st);
                try mm.matmul(&dr.k.mk, st, in, ldi, t, out, dr.mm_part, rows, false);
                dr.bf16_linear_calls += 1;
                sp.endHeadSubGpu(&span, sp.currentSlice());
            },
            .fitq => |f| {
                if (dr.w.fitq == null) return error.DFly2QSADispatchMismatch;
                if (ldi != f.k) return error.DFly2QSABadTensorShape;
                if (rows == 0) return;
                const fs = dr.w.fitq orelse return error.DFly2QSAFitqMissing;
                const kit = if (fs.kit) |*k| k else return error.DFly2QSAFitqMissing;
                const tab = try kit.table(f.ms[0].m.w, out);
                try kit.runObserved(st, fs.kernels(), tab, in, @intCast(rows), LinearHeadObs{ .sp = sp, .prod = prod_sub, .gemv = gemv_sub });
                dr.fitq_linear_calls += 1;
            },
        }
    }

    fn launchRmsNorm(dr: *const Drafter, st: cuda.Stream, x: u64, in_stride: usize, eff_w: u64, out: u64, out_stride: usize, nrows: usize) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(c_longlong, @intCast(in_stride)));
        a.add(eff_w);
        a.add(out);
        a.add(@as(c_longlong, @intCast(out_stride)));
        a.add(dr.config.rms_norm_eps);
        try cuda.launch.launch(dr.k.rmsnorm, .{ .grid = .{ .x = @intCast(nrows) }, .block = .{ .x = 256 } }, st, &a);
    }

    fn launchAddRmsNorm(dr: *const Drafter, st: cuda.Stream, hidden: u64, delta: u64, eff_w: u64, out: u64, nrows: usize) !void {
        var a: cuda.Args = .{};
        a.add(hidden);
        a.add(delta);
        a.add(eff_w);
        a.add(out);
        a.add(dr.config.rms_norm_eps);
        try cuda.launch.launch(dr.k.add_rmsnorm, .{ .grid = .{ .x = @intCast(nrows) }, .block = .{ .x = 256 } }, st, &a);
    }

    fn launchGqa(
        dr: *Drafter,
        st: cuda.Stream,
        li: usize,
        q_ptr: u64,
        k_loc: u64,
        v_loc: u64,
        out_ptr: u64,
        B: usize,
        s_q: usize,
        s_loc_active: usize,
        loc_stride: usize,
    ) !void {
        const kv_p = dr.dev_kv_ptrs + @as(u64, li * 2 * dr.max_bs * 8);
        const idx_p = dr.dev_idx_ptrs + @as(u64, li * dr.max_bs * 8);
        const cnt_p = dr.dev_cnt_ptrs + @as(u64, li * dr.max_bs * 8);
        if (dr.gqa_split) {
            const use_mma8 = dr.gqa_mma and s_q == BLOCK;
            const use_s1_async = s_q == 1 and dr.kv8 and dr.s1_async;
            const use_mma1 = dr.gqa_mma and s_q == 1 and !use_s1_async;
            const n_splits = splitCountForSms(B, s_q, dr.sms, use_mma8 or use_mma1 or use_s1_async);
            var sa: cuda.Args = .{};
            sa.add(q_ptr);
            sa.add(kv_p);
            sa.add(idx_p);
            sa.add(cnt_p);
            sa.add(dr.split_po);
            sa.add(dr.split_pm);
            sa.add(dr.split_pl);
            sa.add(@as(c_int, @intCast(s_q)));
            sa.add(@as(c_int, @intCast(n_splits)));
            sa.add(SCALE);
            if (use_mma8) {
                const fn_mma = if (dr.kv8) dr.k.gqa_split_kv8_mma else dr.k.gqa_split_bf16_mma;
                try cuda.launch.launch(
                    fn_mma,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = 1, .z = @intCast(n_splits) }, .block = .{ .x = 128 } },
                    st,
                    &sa,
                );
            } else if (use_s1_async) {
                try cuda.launch.launch(
                    dr.k.gqa_split_kv8_s1_async,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = 1, .z = @intCast(n_splits) }, .block = .{ .x = 256 } },
                    st,
                    &sa,
                );
            } else if (use_mma1) {
                const fn_s1 = if (dr.kv8) dr.k.gqa_split_kv8_s1_mma else dr.k.gqa_split_bf16_s1_mma;
                try cuda.launch.launch(
                    fn_s1,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = 1, .z = @intCast(n_splits) }, .block = .{ .x = 128 } },
                    st,
                    &sa,
                );
            } else if (s_q >= 4 and (s_q & 3) == 0) {
                const fn_q4 = if (dr.kv8) dr.k.gqa_split_kv8_q4 else dr.k.gqa_split_bf16_q4;
                try cuda.launch.launch(
                    fn_q4,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = @intCast(s_q / 4), .z = @intCast(n_splits) }, .block = .{ .x = 256 } },
                    st,
                    &sa,
                );
            } else if (s_q >= 2 and (s_q & 1) == 0) {
                const fn_q2 = if (dr.kv8) dr.k.gqa_split_kv8_q2 else dr.k.gqa_split_bf16_q2;
                try cuda.launch.launch(
                    fn_q2,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = @intCast(s_q / 2), .z = @intCast(n_splits) }, .block = .{ .x = 256 } },
                    st,
                    &sa,
                );
            } else {
                const fn_split = if (dr.kv8) dr.k.gqa_split_kv8 else dr.k.gqa_split_bf16;
                try cuda.launch.launch(
                    fn_split,
                    .{ .grid = .{ .x = @intCast(B * NKV), .y = @intCast(s_q), .z = @intCast(n_splits) }, .block = .{ .x = 256 } },
                    st,
                    &sa,
                );
            }
            var ma: cuda.Args = .{};
            ma.add(q_ptr);
            ma.add(dr.split_po);
            ma.add(dr.split_pm);
            ma.add(dr.split_pl);
            ma.add(k_loc);
            ma.add(v_loc);
            ma.add(out_ptr);
            ma.add(@as(c_int, @intCast(s_q)));
            ma.add(@as(c_int, @intCast(n_splits)));
            ma.add(@as(c_int, @intCast(s_loc_active)));
            ma.add(@as(c_int, @intCast(loc_stride)));
            ma.add(SCALE);
            try cuda.launch.launch(
                dr.k.gqa_split_merge,
                .{ .grid = .{ .x = @intCast(B), .y = NQ, .z = @intCast(s_q) }, .block = .{ .x = 256 } },
                st,
                &ma,
            );
            dr.gqa_split_calls += 1;
            return;
        }
        var a: cuda.Args = .{};
        a.add(q_ptr);
        a.add(kv_p);
        a.add(idx_p);
        a.add(cnt_p);
        a.add(k_loc);
        a.add(v_loc);
        a.add(out_ptr);
        a.add(@as(c_int, @intCast(s_q)));
        a.add(@as(c_int, @intCast(s_loc_active)));
        a.add(@as(c_int, @intCast(loc_stride)));
        a.add(SCALE);
        const fn_gqa = if (dr.kv8) dr.k.gqa_kv8 else dr.k.gqa_bf16;
        try cuda.launch.launch(
            fn_gqa,
            .{ .grid = .{ .x = @intCast(B), .y = NQ, .z = @intCast(s_q) }, .block = .{ .x = HD } },
            st,
            &a,
        );
        dr.gqa_control_calls += 1;
    }
};

fn projectTargetHead(p: anytype, hidden_in: u64, fallback_out: u64, B: usize) !u64 {
    if (p.k.fitq) |kit| {
        if (p.m.head.fitq) |f| {
            if (B <= kit.head_rows) {
                const tab = try kit.table(f.first(), kit.head);
                try kit.run(p.stream, tab, hidden_in, B);
                return kit.head;
            }
        }
    }
    try copyAsync(p.stream, p.s.mixed, hidden_in, B * H * 2);
    try p.projectHead(fallback_out, B);
    return fallback_out;
}

fn copyAsync(st: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    if (n == 0) return;
    try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, st.handle), "cuMemcpyDtoDAsync");
}

fn uploadAsync(st: cuda.Stream, dst: u64, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    try cuda.copy_source.enqueue(st.d, dst, bytes, st);
}

test "dfly2_qsa: cross-arch splitCountForSms wave-aligns GB10 (48), PRO 4500 (80), and PRO 6000 (188) within SPLIT_MAX_SLOTS" {
    const t = std.testing;
    // 48-SM GB10 (sm_121a):
    try t.expectEqual(@as(usize, 24), splitCountForSms(1, 8, 48, true));
    try t.expectEqual(@as(usize, 12), splitCountForSms(4, 8, 48, true));
    try t.expectEqual(@as(usize, 6), splitCountForSms(8, 8, 48, true));
    try t.expectEqual(@as(usize, 3), splitCountForSms(16, 8, 48, true));
    try t.expectEqual(@as(usize, 48), splitCountForSms(1, 1, 48, true));
    try t.expectEqual(@as(usize, 24), splitCountForSms(4, 1, 48, true));
    try t.expectEqual(@as(usize, 12), splitCountForSms(8, 1, 48, true));
    try t.expectEqual(@as(usize, 3), splitCountForSms(16, 1, 48, true));
    try t.expect(!s1AsyncDefaultForSms(48, true));

    // 80-SM PRO 4500 (sm_120a): exact 2 CTAs/SM for s_q=8 and 4 CTAs/SM for s_q=1 cp.async (0 tail waves):
    try t.expectEqual(@as(usize, 64), splitCountForSms(1, 8, 80, true));
    try t.expectEqual(@as(usize, 20), splitCountForSms(4, 8, 80, true));
    try t.expectEqual(@as(usize, 10), splitCountForSms(8, 8, 80, true));
    try t.expectEqual(@as(usize, 5), splitCountForSms(16, 8, 80, true));
    try t.expectEqual(@as(usize, 64), splitCountForSms(1, 1, 80, true));
    try t.expectEqual(@as(usize, 40), splitCountForSms(4, 1, 80, true));
    try t.expectEqual(@as(usize, 20), splitCountForSms(8, 1, 80, true));
    try t.expectEqual(@as(usize, 10), splitCountForSms(16, 1, 80, true));
    try t.expect(!s1AsyncDefaultForSms(80, true));
    try t.expect(!hcForkDefaultForSms(82));
    try t.expect(hcForkDefaultForSms(188));

    // 188-SM PRO 6000 (sm_120a): exact 188-SM wave-aligned splits:
    try t.expectEqual(@as(usize, 48), splitCountForSms(1, 8, 188, true));
    try t.expectEqual(@as(usize, 23), splitCountForSms(4, 8, 188, true));
    try t.expectEqual(@as(usize, 11), splitCountForSms(8, 8, 188, true));
    try t.expectEqual(@as(usize, 11), splitCountForSms(16, 8, 188, true));
    try t.expectEqual(@as(usize, 94), splitCountForSms(1, 1, 188, true));
    try t.expectEqual(@as(usize, 47), splitCountForSms(4, 1, 188, true));
    try t.expectEqual(@as(usize, 23), splitCountForSms(8, 1, 188, true));
    try t.expectEqual(@as(usize, 23), splitCountForSms(16, 1, 188, true));
    try t.expect(!s1AsyncDefaultForSms(188, true));
    try t.expect(s1AsyncDefaultForSms(188, false));

    // Invariant: B * s_q * splitCountForSms <= SPLIT_MAX_SLOTS across all SM counts & batch sizes.
    for ([_]u32{ 0, 48, 80, 128, 188 }) |sm| {
        for ([_]usize{ 1, 2, 4, 8, 16 }) |b| {
            for ([_]usize{ 1, 8 }) |sq| {
                const sp = splitCountForSms(b, sq, sm, true);
                try t.expect(sp >= 1);
                try t.expect(b * sq * sp <= SPLIT_MAX_SLOTS);
            }
        }
    }
}
